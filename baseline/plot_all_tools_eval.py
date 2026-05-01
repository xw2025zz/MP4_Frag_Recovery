#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt


def load_rows(csv_path: Path):
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot proposed + baseline evaluation results.")
    parser.add_argument("csv_path", help="Path to all_tools_eval.csv")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    out_dir = Path(args.out_dir) if args.out_dir else csv_path.parent / "plots_all_tools"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)

    modes = sorted({r["mode"] for r in rows})
    tools = sorted({r["tool"] for r in rows})

    metrics = [
        ("best_overall_score", "Best Overall Score"),
        ("decodable", "Decodable"),
        ("container_readable", "Container Readable"),
        ("best_box_score", "Best Box Score"),
        ("best_duration_similarity", "Best Duration Similarity"),
    ]

    for metric_key, metric_title in metrics:
        series = defaultdict(list)

        for tool in tools:
            by_mode = {r["mode"]: r for r in rows if r["tool"] == tool}
            for mode in modes:
                v = by_mode.get(mode, {}).get(metric_key, "0")
                try:
                    series[tool].append(float(v))
                except Exception:
                    series[tool].append(0.0)

        plt.figure(figsize=(8, 5))
        for tool in tools:
            plt.plot(modes, series[tool], marker="o", label=tool)

        plt.title(metric_title)
        plt.xlabel("Mode")
        plt.ylabel(metric_title)
        plt.legend()
        plt.tight_layout()

        out_path = out_dir / f"{metric_key}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"[OK] Saved plot: {out_path}")


if __name__ == "__main__":
    main()
