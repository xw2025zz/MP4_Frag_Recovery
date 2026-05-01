#!/usr/bin/env python3
"""
Generate fragment adjacency plots for each sample/mode.
Uses mapping.json from dataset/ and recovery_result.json from output/.
For each sample, saves:
  - evaluation/adjacency_plots/<sample>/<sample>_<mode>.png (one per mode)
  - evaluation/adjacency_plots/<sample>/metrics_summary.txt
"""

import argparse
import csv
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------
# Helper functions for interval matching
# ----------------------------------------------------------------------

def interval_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Overlap length of two half-open intervals [start, end)."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))

def load_gt_fragments(mapping_path: Path) -> List[Dict]:
    """
    Load ground truth fragments from mapping.json.
    Excludes noise and metadata fragments.
    Only includes fragments with source_start, source_end, original_order.
    """
    with open(mapping_path, 'r') as f:
        data = json.load(f)
    fragments = []
    for item in data.get("fragments", []):
        # Exclude noise and metadata
        if item.get("is_noise") or item.get("is_metadata"):
            continue
        start = item.get("source_start")
        end = item.get("source_end")
        order = item.get("original_order")
        if start is None or end is None or order is None:
            continue
        fragments.append({
            "original_order": str(order),
            "start": start,
            "end": end + 1   # convert to exclusive end
        })
    fragments.sort(key=lambda x: int(x["original_order"]))
    return fragments

def load_pred_orders(recovery_path: Path, gt_fragments: List[Dict]) -> List[str]:
    """Extract predicted intervals from recovery_result.json and map to GT original_order."""
    with open(recovery_path, 'r') as f:
        data = json.load(f)

    # Locate selected_fragments
    selected = None
    for key in ["selected_fragments", "scan_result", "fragments"]:
        if key in data:
            selected = data[key]
            break
    if not selected and isinstance(data, list):
        selected = data
    if not selected:
        raise ValueError(f"Cannot find selected_fragments in {recovery_path}")

    # Parse intervals
    intervals = []
    for item in selected:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            intervals.append((int(item[0]), int(item[1])))
        elif isinstance(item, dict):
            s = item.get("start") or item.get("start_offset")
            e = item.get("end") or item.get("end_offset")
            if s is not None and e is not None:
                intervals.append((int(s), int(e)))

    # Match each interval to best overlapping GT fragment
    pred_orders = []
    for pred in intervals:
        best_gt = None
        best_overlap = 0
        for gt in gt_fragments:
            ov = interval_overlap(pred, (gt["start"], gt["end"]))
            if ov > best_overlap:
                best_overlap = ov
                best_gt = gt
        if best_gt:
            gt_len = best_gt["end"] - best_gt["start"]
            if gt_len > 0 and best_overlap / gt_len >= 0.1:
                pred_orders.append(best_gt["original_order"])

    # Deduplicate preserving order
    seen = set()
    unique = []
    for o in pred_orders:
        if o not in seen:
            unique.append(o)
            seen.add(o)
    return unique

def compute_metrics(gt_ids: List[str], pred_ids: List[str]) -> Dict:
    """
    Compute adjacency-based metrics.
    Returns dict with:
        total_gt_pairs, total_pred_pairs, correct_pairs, false_pairs,
        missed_pairs, seq_accuracy, precision
    """
    n = len(gt_ids)
    gt_index = {fid: idx for idx, fid in enumerate(gt_ids)}
    pred_pairs = [(pred_ids[i], pred_ids[i+1]) for i in range(len(pred_ids)-1)]

    correct_pairs = 0
    false_pairs = 0
    for a, b in pred_pairs:
        if a in gt_index and b in gt_index:
            if gt_index[b] == gt_index[a] + 1:
                correct_pairs += 1
            else:
                false_pairs += 1
        else:
            false_pairs += 1

    total_gt_pairs = max(0, n-1)
    total_pred_pairs = len(pred_pairs)
    missed_pairs = total_gt_pairs - correct_pairs
    seq_accuracy = correct_pairs / total_gt_pairs if total_gt_pairs > 0 else 1.0
    precision = correct_pairs / total_pred_pairs if total_pred_pairs > 0 else 1.0

    return {
        "total_gt_pairs": total_gt_pairs,
        "total_pred_pairs": total_pred_pairs,
        "correct_pairs": correct_pairs,
        "false_pairs": false_pairs,
        "missed_pairs": missed_pairs,
        "seq_accuracy": seq_accuracy,
        "precision": precision,
    }

# ----------------------------------------------------------------------
# Plotting function
# ----------------------------------------------------------------------

def plot_fragment_adjacency(
    gt_ids: List[str],
    pred_ids: List[str],
    output_path: str,
    title: str = "Fragment Sequence Accuracy",
    figsize: Tuple[int, int] = (14, 3)
):
    """Generate adjacency diagram with green correct arrows, red wrong arrows, gray dashed missing."""
    n = len(gt_ids)
    gt_index = {fid: idx for idx, fid in enumerate(gt_ids)}
    recovered = [fid in pred_ids for fid in gt_ids]

    # Build predicted adjacency pairs
    pred_pairs = [(pred_ids[i], pred_ids[i+1]) for i in range(len(pred_ids)-1)]
    
    # Classify pairs
    correct_pairs = []
    wrong_pairs = []
    for a, b in pred_pairs:
        if a in gt_index and b in gt_index:
            if gt_index[b] == gt_index[a] + 1:
                correct_pairs.append((a,b))
            else:
                wrong_pairs.append((a,b))
        else:
            wrong_pairs.append((a,b))

    total_gt_pairs = n - 1
    correct_count = len(correct_pairs)
    seq_acc = correct_count / total_gt_pairs if total_gt_pairs > 0 else 1.0
    precision = correct_count / len(pred_pairs) if pred_pairs else 1.0

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.5, n-0.5)
    ax.set_ylim(-0.5, 1.2)
    ax.set_aspect('auto')

    # Draw fragment blocks
    for i, fid in enumerate(gt_ids):
        color = '#5a9bd5' if recovered[i] else '#d3d3d3'
        rect = patches.Rectangle((i-0.4, 0.2), 0.8, 0.6, linewidth=1, edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(i, 0.5, fid, ha='center', va='center', fontsize=10)

    # 1) Green correct arcs (above)
    y_correct = 0.95
    for a, b in correct_pairs:
        i = gt_index[a]
        j = gt_index[b]
        ax.annotate("", xy=(j-0.5, y_correct), xytext=(i+0.5, y_correct),
                    arrowprops=dict(arrowstyle="->", color='green', lw=2, connectionstyle="arc3,rad=0.2"))

    # 2) Gray dashed lines for missing GT adjacencies (above)
    y_missing = 0.95
    for i in range(n-1):
        a = gt_ids[i]
        b = gt_ids[i+1]
        if (a, b) not in correct_pairs:
            ax.plot([i-0.5, i+0.5], [y_missing, y_missing], 'k--', lw=1, alpha=0.6, color='gray')

    # 3) Red wrong arcs (below)
    y_wrong = -0.15
    for a, b in wrong_pairs:
        i = gt_index.get(a)
        j = gt_index.get(b)
        if i is not None and j is not None:
            ax.annotate("", xy=(j-0.5, y_wrong), xytext=(i+0.5, y_wrong),
                        arrowprops=dict(arrowstyle="->", color='red', lw=2, connectionstyle="arc3,rad=0.2"))
            mid_x = (i + j) / 2
            ax.text(mid_x, y_wrong - 0.1, "wrong", ha='center', fontsize=8, color='red')

    # Legend
    legend_elements = [
        patches.Patch(facecolor='#5a9bd5', edgecolor='black', label='Recovered fragment'),
        patches.Patch(facecolor='#d3d3d3', edgecolor='black', label='Missing fragment'),
        FancyArrowPatch((0,0), (1,0), arrowstyle='->', color='green', lw=2, label='Correct adjacency'),
        Line2D([0], [0], color='gray', lw=1, linestyle='--', label='Missing GT adjacency'),
        FancyArrowPatch((0,0), (1,0), arrowstyle='->', color='red', lw=2, label='Wrong adjacency')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)

    ax.set_xticks(range(n))
    ax.set_xticklabels([f"Frag {fid}" for fid in gt_ids], rotation=45, ha='right')
    ax.set_yticks([])
    for spine in ['top','right','left','bottom']:
        ax.spines[spine].set_visible(False)

    textstr = (f"Fragment Sequence Accuracy = {correct_count}/{total_gt_pairs} = {seq_acc:.3f}\n"
               f"Precision = {correct_count}/{len(pred_pairs)} = {precision:.3f}")
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved: {output_path}")

# ----------------------------------------------------------------------
# Main orchestration
# ----------------------------------------------------------------------

def generate_plots(
    samples: List[str],
    modes: List[str],
    dataset_root: Path,
    output_root: Path,
    plot_dir: Path,
    csv_path: Optional[Path] = None
):
    """Generate plots and metrics summary for each sample."""
    # Read existing CSV if provided
    rows = []
    fieldnames = None
    if csv_path and csv_path.exists():
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

    for sample in samples:
        sample_plot_dir = plot_dir / sample
        sample_plot_dir.mkdir(parents=True, exist_ok=True)
        
        sample_metrics = []

        for mode in modes:
            mapping_file = dataset_root / sample / mode / "mapping.json"
            recovery_file = output_root / sample / mode / "recovery_result.json"

            if not mapping_file.exists():
                print(f"Skip {sample}/{mode}: mapping.json not found at {mapping_file}")
                continue
            if not recovery_file.exists():
                print(f"Skip {sample}/{mode}: recovery_result.json not found at {recovery_file}")
                continue

            # Load ground truth fragments (excludes metadata and noise)
            gt_frags = load_gt_fragments(mapping_file)
            if not gt_frags:
                print(f"Skip {sample}/{mode}: no valid GT fragments (all metadata/noise?)")
                continue
            gt_ids = [f["original_order"] for f in gt_frags]

            # Load predicted orders
            try:
                pred_ids = load_pred_orders(recovery_file, gt_frags)
            except Exception as e:
                print(f"Error processing {sample}/{mode}: {e}")
                continue

            if not pred_ids:
                print(f"Warning: no predicted fragments matched for {sample}/{mode}")

            # Compute metrics
            metrics = compute_metrics(gt_ids, pred_ids)
            sample_metrics.append((mode, gt_ids, pred_ids, metrics))

            # Generate plot
            plot_filename = f"{sample}_{mode}.png"
            plot_path = sample_plot_dir / plot_filename
            plot_fragment_adjacency(
                gt_ids,
                pred_ids,
                output_path=str(plot_path),
                title=f"Fragment Sequence Accuracy - {sample}/{mode}"
            )

            # Update CSV if needed
            if csv_path and fieldnames:
                for row in rows:
                    if row.get("sample_id") == sample and row.get("mode") == mode:
                        row["adjacency_plot"] = str(plot_path)
                        break

        # Write metrics summary for this sample
        if sample_metrics:
            summary_path = sample_plot_dir / "metrics_summary.txt"
            with open(summary_path, 'w') as f:
                f.write(f"Partial Reconstruction Analysis - {sample}\n")
                f.write("=" * 60 + "\n\n")
                for mode, gt_ids, pred_ids, metrics in sample_metrics:
                    pred_order_str = ", ".join(pred_ids) if pred_ids else "None"
                    f.write(f"Mode: {mode}\n")
                    f.write(f"  Ground Truth Fragment Order: {', '.join(gt_ids)}\n")
                    f.write(f"  Reconstructed Fragment Order: {pred_order_str}\n")
                    f.write(f"  Ground Truth Adjacent Pairs: {metrics['total_gt_pairs']}\n")
                    f.write(f"  Reconstructed Adjacent Pairs: {metrics['total_pred_pairs']}\n")
                    f.write(f"  Correctly identified: {metrics['correct_pairs']} pairs\n")
                    f.write(f"  False adjacency: {metrics['false_pairs']} pairs\n")
                    f.write(f"  Missed pairs: {metrics['missed_pairs']} pairs\n")
                    f.write(f"  Fragment Sequence Accuracy = {metrics['correct_pairs']}/{metrics['total_gt_pairs']} = {metrics['seq_accuracy']:.3f} ({metrics['seq_accuracy']*100:.1f}%)\n")
                    f.write(f"  Precision = {metrics['correct_pairs']}/{metrics['total_pred_pairs']} = {metrics['precision']:.3f} ({metrics['precision']*100:.1f}%)\n\n")
                f.write("KEY ADVANTAGE:\n")
                f.write("This metric handles partial reconstruction gracefully by evaluating adjacency relationships rather than requiring complete sequence alignment.\n")
            print(f"Saved metrics summary: {summary_path}")

    # Write back CSV if modified
    if csv_path and fieldnames:
        if 'adjacency_plot' not in fieldnames:
            fieldnames = list(fieldnames) + ['adjacency_plot']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Updated CSV: {csv_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate fragment adjacency plots from reconstruction results.")
    parser.add_argument("--samples", nargs="+", required=True, help="Sample names e.g., video_sample_05")
    parser.add_argument("--modes", nargs="+", required=True, help="Mode names e.g., mode_A mode_B")
    parser.add_argument("--dataset-root", default="dataset", help="Root directory of dataset (contains sample/mode/mapping.json)")
    parser.add_argument("--output-root", default="output", help="Root directory of output (contains sample/mode/recovery_result.json)")
    parser.add_argument("--plot-dir", default="evaluation/adjacency_plots", help="Base directory for plots (subdirs per sample)")
    parser.add_argument("--csv", help="Optional CSV file (evaluation_results.csv) to add plot column")
    args = parser.parse_args()

    generate_plots(
        samples=args.samples,
        modes=args.modes,
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        plot_dir=Path(args.plot_dir),
        csv_path=Path(args.csv) if args.csv else None
    )

if __name__ == "__main__":
    main()
