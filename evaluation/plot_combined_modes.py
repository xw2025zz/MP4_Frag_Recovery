#!/usr/bin/env python3
"""
Generate combined adjacency plots and metrics summary for each sample.
Outputs:
  - evaluation/adjacency_plots/<sample>/combined_modes.png
  - evaluation/adjacency_plots/<sample>/metrics_summary.txt
"""

import argparse
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# ----------------------------------------------------------------------
# Helper functions for fragment matching
# ----------------------------------------------------------------------

def interval_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Overlap length of two half-open intervals [start, end)."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))

def load_gt_fragments(mapping_path: Path) -> List[Dict]:
    """Load ground truth fragments from mapping.json."""
    with open(mapping_path, 'r') as f:
        data = json.load(f)
    fragments = []
    for item in data.get("fragments", []):
        if item.get("is_noise"):
            continue
        start = item.get("source_start")
        end = item.get("source_end")
        order = item.get("original_order")
        if start is None or end is None or order is None:
            continue
        fragments.append({
            "original_order": str(order),
            "start": start,
            "end": end + 1   # to exclusive
        })
    fragments.sort(key=lambda x: int(x["original_order"]))
    return fragments

def load_pred_orders(recovery_path: Path, gt_fragments: List[Dict]) -> List[str]:
    """Extract predicted intervals and map to GT original_order."""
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

    # Match intervals to GT fragments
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

def draw_adjacency_subplot(ax, gt_ids: List[str], pred_ids: List[str], title: str):
    """Draw a single adjacency diagram on given Axes."""
    n = len(gt_ids)
    gt_index = {fid: idx for idx, fid in enumerate(gt_ids)}
    recovered = [fid in pred_ids for fid in gt_ids]

    pred_pairs = [(pred_ids[i], pred_ids[i+1]) for i in range(len(pred_ids)-1)]
    correct_adj = []
    for a, b in pred_pairs:
        if a in gt_index and b in gt_index:
            correct_adj.append(gt_index[b] == gt_index[a] + 1)
        else:
            correct_adj.append(False)

    correct_count = sum(correct_adj)
    total_gt_adj = max(0, n-1)
    seq_acc = correct_count / total_gt_adj if total_gt_adj > 0 else 1.0
    precision = correct_count / len(pred_pairs) if pred_pairs else 1.0

    ax.set_xlim(-0.5, n-0.5)
    ax.set_ylim(-0.4, 1.1)
    ax.set_aspect('auto')

    # Draw fragment blocks
    for i, fid in enumerate(gt_ids):
        color = '#5a9bd5' if recovered[i] else '#d3d3d3'
        rect = patches.Rectangle((i-0.4, 0.2), 0.8, 0.6, linewidth=1, edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(i, 0.5, fid, ha='center', va='center', fontsize=8)

    # GT adjacencies (top green or gray dashed)
    y_top = 0.95
    for i in range(n-1):
        a_fid = gt_ids[i]
        b_fid = gt_ids[i+1]
        if (a_fid, b_fid) in pred_pairs:
            ax.annotate("", xy=(i+0.5, y_top), xytext=(i-0.5, y_top),
                        arrowprops=dict(arrowstyle="->", color='green', lw=1.5, connectionstyle="arc3,rad=0.2"))
        else:
            ax.plot([i-0.5, i+0.5], [y_top, y_top], 'k--', lw=0.8, alpha=0.5, color='gray')

    # Wrong adjacencies (bottom red)
    y_bottom = -0.1
    for (a,b), correct in zip(pred_pairs, correct_adj):
        if not correct:
            a_idx = gt_index.get(a)
            b_idx = gt_index.get(b)
            if a_idx is not None and b_idx is not None:
                ax.annotate("", xy=(b_idx-0.5, y_bottom), xytext=(a_idx+0.5, y_bottom),
                            arrowprops=dict(arrowstyle="->", color='red', lw=1.5, connectionstyle="arc3,rad=0.2"))
                ax.text((a_idx+b_idx)/2, y_bottom-0.15, "wrong", ha='center', fontsize=6, color='red')

    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{fid}" for fid in gt_ids], rotation=45, ha='right', fontsize=7)
    ax.set_yticks([])
    for spine in ['top','right','left','bottom']:
        ax.spines[spine].set_visible(False)

    # Metrics text box
    textstr = f"Seq Acc: {seq_acc:.3f}  Prec: {precision:.3f}"
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_title(title, fontsize=10)

# ----------------------------------------------------------------------
# Main orchestration
# ----------------------------------------------------------------------

def process_sample(
    sample: str,
    modes: List[str],
    dataset_root: Path,
    output_root: Path,
    plot_dir: Path,
) -> None:
    """Generate combined plot and metrics summary for one sample."""
    sample_plot_dir = plot_dir / sample
    sample_plot_dir.mkdir(parents=True, exist_ok=True)

    mode_results = []  # list of (mode, gt_ids, pred_ids, metrics)

    for mode in modes:
        mapping_file = dataset_root / sample / mode / "mapping.json"
        recovery_file = output_root / sample / mode / "recovery_result.json"

        if not mapping_file.exists():
            print(f"Skip {sample}/{mode}: mapping.json not found")
            continue
        if not recovery_file.exists():
            print(f"Skip {sample}/{mode}: recovery_result.json not found")
            continue

        try:
            gt_frags = load_gt_fragments(mapping_file)
            gt_ids = [f["original_order"] for f in gt_frags]
            pred_ids = load_pred_orders(recovery_file, gt_frags)
            metrics = compute_metrics(gt_ids, pred_ids)
            mode_results.append((mode, gt_ids, pred_ids, metrics))
        except Exception as e:
            print(f"Error processing {sample}/{mode}: {e}")

    if not mode_results:
        print(f"No valid data for sample {sample}")
        return

    # 1. Generate combined figure (subplots)
    n_modes = len(mode_results)
    n_cols = 3
    n_rows = (n_modes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 2.5))
    # Flatten axes
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (mode, gt_ids, pred_ids, metrics) in enumerate(mode_results):
        draw_adjacency_subplot(axes[idx], gt_ids, pred_ids, title=mode)

    # Hide unused subplots
    for idx in range(len(mode_results), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f"Fragment Sequence Accuracy - {sample}", fontsize=14, y=1.02)
    plt.tight_layout()
    combined_img = sample_plot_dir / "combined_modes.png"
    plt.savefig(combined_img, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved combined plot: {combined_img}")

    # 2. Generate metrics summary text file
    summary_file = sample_plot_dir / "metrics_summary.txt"
    with open(summary_file, 'w') as f:
        f.write(f"Partial Reconstruction Analysis - {sample}\n")
        f.write("=" * 60 + "\n\n")
        for mode, _, _, metrics in mode_results:
            f.write(f"Mode: {mode}\n")
            f.write(f"  Ground Truth Adjacent Pairs: {metrics['total_gt_pairs']}\n")
            f.write(f"  Reconstructed Adjacent Pairs: {metrics['total_pred_pairs']}\n")
            f.write(f"  Correctly identified: {metrics['correct_pairs']} pairs\n")
            f.write(f"  False adjacency: {metrics['false_pairs']} pairs\n")
            f.write(f"  Missed pairs: {metrics['missed_pairs']} pairs\n")
            f.write(f"  Fragment Sequence Accuracy = {metrics['correct_pairs']}/{metrics['total_gt_pairs']} = {metrics['seq_accuracy']:.3f} ({metrics['seq_accuracy']*100:.1f}%)\n")
            f.write(f"  Precision = {metrics['correct_pairs']}/{metrics['total_pred_pairs']} = {metrics['precision']:.3f} ({metrics['precision']*100:.1f}%)\n\n")
        f.write("KEY ADVANTAGE:\n")
        f.write("This metric handles partial reconstruction gracefully by evaluating adjacency relationships rather than requiring complete sequence alignment.\n")
    print(f"Saved metrics summary: {summary_file}")

def main():
    parser = argparse.ArgumentParser(description="Generate combined adjacency plots and metrics summary per sample.")
    parser.add_argument("--samples", nargs="+", required=True, help="Sample names e.g., video_sample_05 video_sample_09")
    parser.add_argument("--modes", nargs="+", required=True, help="Mode names e.g., mode_A mode_B mode_C mode_D mode_E")
    parser.add_argument("--dataset-root", default="dataset", help="Root directory of dataset")
    parser.add_argument("--output-root", default="output", help="Root directory of reconstruction output")
    parser.add_argument("--plot-dir", default="evaluation/adjacency_plots", help="Base directory for outputs (subdirs per sample)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)
    plot_dir = Path(args.plot_dir)

    for sample in args.samples:
        process_sample(sample, args.modes, dataset_root, output_root, plot_dir)

if __name__ == "__main__":
    main()
