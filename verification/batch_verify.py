#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
verification/batch_verify.py

Batch verification runner for reconstructed MP4 files.

Example:
    python verification/batch_verify.py output --csv results/verification_results.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from verification.verifier import MultiLayerVerifier, append_result_to_csv


def collect_mp4_files(root: Path, recursive: bool = True) -> List[Path]:
    if recursive:
        return sorted(root.rglob("*.mp4"))
    return sorted(root.glob("*.mp4"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch verify reconstructed MP4 files.")
    parser.add_argument("input_root", help="Root directory containing MP4 files")
    parser.add_argument("--csv", required=True, help="Output CSV file")
    parser.add_argument("--non-recursive", action="store_true", help="Disable recursive scan")
    parser.add_argument("--summary-json", help="Optional summary JSON output")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    mp4_files = collect_mp4_files(input_root, recursive=not args.non_recursive)
    verifier = MultiLayerVerifier()

    total = 0
    reliable = 0
    structure_pass = 0
    decode_pass = 0
    frame_pass = 0
    failed_files = []

    for mp4_file in mp4_files:
        total += 1
        try:
            result = verifier.verify(mp4_file)
            append_result_to_csv(result, args.csv)

            if result.forensically_reliable:
                reliable += 1
            if result.structure.pass_status:
                structure_pass += 1
            if result.decoding.pass_status:
                decode_pass += 1
            if result.frame.pass_status:
                frame_pass += 1

            print(f"[OK] {mp4_file} | score={result.integrity_score} | reliable={result.forensically_reliable}")
        except Exception as exc:
            failed_files.append({"file": str(mp4_file), "error": str(exc)})
            print(f"[FAIL] {mp4_file} | error={exc}")

    summary = {
        "input_root": str(input_root),
        "total_files": total,
        "forensically_reliable_count": reliable,
        "structure_pass_count": structure_pass,
        "decode_pass_count": decode_pass,
        "frame_pass_count": frame_pass,
        "failed_files": failed_files,
    }

    print("=" * 60)
    print("Batch Verification Summary")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

    if args.summary_json:
        out = Path(args.summary_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
