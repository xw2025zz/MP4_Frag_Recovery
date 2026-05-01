#!/usr/bin/env python3
"""
Plot fragment adjacency accuracy (similar to thesis diagram).
Input: ground truth fragment IDs (ordered list) and predicted fragment order (list of IDs).
Output: PNG image showing recovered fragments and correct/incorrect adjacencies.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import List, Tuple

def plot_fragment_adjacency(
    gt_ids: List[str],           # ground truth fragment IDs in order
    pred_ids: List[str],         # predicted fragment IDs in order (deduplicated)
    output_path: str = "adjacency_plot.png",
    title: str = "Fragment Sequence Accuracy",
    figsize: Tuple[int, int] = (14, 3)
):
    """
    gt_ids: e.g., ['frag_0','frag_1','frag_2',...] or simply ['1','2','3']
    pred_ids: e.g., ['frag_0','frag_1','frag_3','frag_4'] (missing some, wrong order possible)
    """
    n = len(gt_ids)
    # Map each fragment ID to its index in GT (for adjacency check)
    gt_index = {fid: idx for idx, fid in enumerate(gt_ids)}

    # Mark which fragments are recovered (present in pred_ids, keep first occurrence order)
    recovered = [fid in pred_ids for fid in gt_ids]

    # Determine adjacency correctness
    correct_adj = []
    pred_adj_pairs = []
    # Build predicted adjacency pairs from pred_ids
    for i in range(len(pred_ids)-1):
        a, b = pred_ids[i], pred_ids[i+1]
        pred_adj_pairs.append((a,b))
        if a in gt_index and b in gt_index:
            # correct if b's GT index == a's GT index + 1
            if gt_index[b] == gt_index[a] + 1:
                correct_adj.append(True)
            else:
                correct_adj.append(False)
        else:
            correct_adj.append(False)

    # Compute metrics
    total_gt_adj = max(0, n-1)
    correct_count = sum(correct_adj)
    seq_acc = correct_count / total_gt_adj if total_gt_adj > 0 else 1.0
    precision = correct_count / len(pred_adj_pairs) if pred_adj_pairs else 1.0

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.5, n-0.5)
    ax.set_ylim(-0.5, 1.2)
    ax.set_aspect('auto')

    # Draw background for each fragment
    for i, fid in enumerate(gt_ids):
        color = '#5a9bd5' if recovered[i] else '#d3d3d3'   # blue if recovered, gray if missing
        rect = patches.Rectangle((i-0.4, 0.2), 0.8, 0.6, linewidth=1, edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(i, 0.5, str(fid), ha='center', va='center', fontsize=10)

    # Draw adjacency arcs above fragments
    y_arc = 0.95
    for i in range(n-1):
        a_fid = gt_ids[i]
        b_fid = gt_ids[i+1]
        # Check if this GT pair exists in predicted adjacencies (and is correct)
        pair = (a_fid, b_fid)
        if pair in pred_adj_pairs:
            # correct adjacency
            ax.annotate("", xy=(i+0.5, y_arc), xytext=(i-0.5, y_arc),
                        arrowprops=dict(arrowstyle="->", color='green', lw=2, connectionstyle="arc3,rad=0.2"))
        else:
            # missing adjacency: dashed gray line
            ax.plot([i-0.5, i+0.5], [y_arc, y_arc], 'k--', lw=1, alpha=0.5, color='gray')
    # Draw predicted adjacencies that are incorrect (red arcs below the fragments)
    y_arc_bottom = -0.1
    for pair, correct in zip(pred_adj_pairs, correct_adj):
        if not correct:
            a_idx = gt_index.get(pair[0])
            b_idx = gt_index.get(pair[1])
            if a_idx is not None and b_idx is not None:
                ax.annotate("", xy=(b_idx-0.5, y_arc_bottom), xytext=(a_idx+0.5, y_arc_bottom),
                            arrowprops=dict(arrowstyle="->", color='red', lw=2, connectionstyle="arc3,rad=0.2"))
                # mark the wrong adjacency text
                ax.text((a_idx+b_idx)/2, y_arc_bottom-0.15, "wrong", ha='center', fontsize=8, color='red')

    # Labels and title
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"Frag {fid}" for fid in gt_ids], rotation=45, ha='right')
    ax.set_yticks([])
    ax.set_ylim(-0.4, 1.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    # Add metric text box
    textstr = f"Fragment Sequence Accuracy = {correct_count}/{total_gt_adj} = {seq_acc:.3f}\nPrecision = {correct_count}/{len(pred_adj_pairs)} = {precision:.3f}"
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {output_path}")
    print(f"Sequence Accuracy: {seq_acc:.3f} ({correct_count}/{total_gt_adj})")
    print(f"Precision: {precision:.3f} ({correct_count}/{len(pred_adj_pairs)})")

# Example usage (if run standalone)
if __name__ == "__main__":
    # Simulate data from the thesis diagram: GT fragments 1..10, predicted order [2,3,4,6,7]
    gt = [str(i) for i in range(1, 11)]
    pred = ["2","3","4","6","7"]
    plot_fragment_adjacency(gt, pred, "adjacency_example.png", title="Partial Reconstruction Example")
