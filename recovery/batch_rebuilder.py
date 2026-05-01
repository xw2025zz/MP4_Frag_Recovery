#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

from recovery.mp4_rebuilder import MP4Rebuilder


VALID_MODES = ["mode_A", "mode_B", "mode_C", "mode_D", "mode_E"]


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    """Save a Python object as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def find_dd_file(mode_dir: Path) -> Optional[Path]:
    """
    Find the .dd pool file in one mode directory.
    """
    dd_files = sorted([p for p in mode_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dd"])
    if not dd_files:
        return None
    return dd_files[0]


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    """
    Load JSON file if it exists.
    """
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def rebuild_one_mode(
    sample_dir: str,
    mode_dir: str,
    output_root: str = "output",
    keep_h264: bool = False,
) -> Dict[str, Any]:
    """
    Rebuild MP4 for one mode directory using MP4Rebuilder.

    This function:
    - locates the .dd file
    - runs MP4Rebuilder
    - reads the generated recovery_result.json if available
    - writes a compact per-mode summary JSON
    """
    sample_dir_path = Path(sample_dir).resolve()
    mode_dir_path = Path(mode_dir).resolve()

    dd_path = find_dd_file(mode_dir_path)
    if dd_path is None:
        result = {
            "sample_dir": str(sample_dir_path),
            "mode_dir": str(mode_dir_path),
            "mode_name": mode_dir_path.name,
            "dd_path": None,
            "success": False,
            "error": "no .dd file found",
            "output_mp4": None,
            "intermediate_h264": None,
            "scan_mode": None,
            "fragment_count": None,
            "selected_fragments": None,
            "reassembly_result": None,
            "recovery_result_json": None,
        }
        fallback_json = mode_dir_path / "batch_rebuild_result.json"
        save_json(fallback_json, result)
        return result

    rebuilder = MP4Rebuilder(str(dd_path), output_root=output_root)

    error_msg: Optional[str] = None
    try:
        rebuild_ok = rebuilder.rebuild(keep_h264=keep_h264)
    except Exception as e:
        rebuild_ok = False
        error_msg = str(e)

    output_mp4 = rebuilder._get_output_mp4_path()
    recovery_json_path = output_mp4.parent / "recovery_result.json"
    recovery_detail = load_json_if_exists(recovery_json_path)

    result: Dict[str, Any] = {
        "sample_dir": str(sample_dir_path),
        "mode_dir": str(mode_dir_path),
        "mode_name": mode_dir_path.name,
        "dd_path": str(dd_path),
        "success": rebuild_ok,
        "error": error_msg,
        "output_mp4": str(output_mp4),
        "intermediate_h264": None,
        "scan_mode": None,
        "fragment_count": None,
        "selected_fragments": None,
        "reassembly_result": None,
        "recovery_result_json": str(recovery_json_path),
    }

    if recovery_detail:
        result["intermediate_h264"] = recovery_detail.get("intermediate_h264")
        result["scan_mode"] = recovery_detail.get("scan_mode")
        result["fragment_count"] = recovery_detail.get("fragment_count")
        result["selected_fragments"] = recovery_detail.get("selected_fragments")
        result["reassembly_result"] = recovery_detail.get("reassembly_result")

        # Prefer the detailed success flag if present
        if "success" in recovery_detail:
            result["success"] = bool(recovery_detail.get("success"))

        # If no explicit error_msg from exception, inherit from recovery detail
        if error_msg is None and recovery_detail.get("error"):
            result["error"] = recovery_detail.get("error")

    # Save one compact summary next to the rebuilt output
    summary_json_path = output_mp4.with_suffix(".json")
    save_json(summary_json_path, result)

    return result


def rebuild_sample(
    sample_dir: str,
    mode_names: Optional[List[str]] = None,
    output_root: str = "output",
    keep_h264: bool = False,
) -> Dict[str, Any]:
    """
    Rebuild one sample across all requested modes.
    """
    sample_dir_path = Path(sample_dir).resolve()

    if mode_names is None:
        mode_names = list(VALID_MODES)

    summary: Dict[str, Any] = {}

    for mode_name in mode_names:
        mode_dir = sample_dir_path / mode_name
        if not mode_dir.is_dir():
            summary[mode_name] = {
                "sample_dir": str(sample_dir_path),
                "mode_dir": str(mode_dir),
                "mode_name": mode_name,
                "success": False,
                "error": "mode directory not found",
                "output_mp4": None,
                "intermediate_h264": None,
                "scan_mode": None,
                "fragment_count": None,
                "selected_fragments": None,
                "reassembly_result": None,
                "recovery_result_json": None,
            }
            continue

        summary[mode_name] = rebuild_one_mode(
            sample_dir=str(sample_dir_path),
            mode_dir=str(mode_dir),
            output_root=output_root,
            keep_h264=keep_h264,
        )

    return summary


def rebuild_batch(
    dataset_root: str,
    mode_names: Optional[List[str]] = None,
    output_root: str = "output",
    keep_h264: bool = False,
) -> Dict[str, Any]:
    """
    Batch rebuild MP4 for all video_sample_* folders under dataset_root.
    """
    dataset_root_path = Path(dataset_root).resolve()
    output_root_path = Path(output_root).resolve()

    if mode_names is None:
        mode_names = list(VALID_MODES)

    if not dataset_root_path.is_dir():
        raise ValueError(f"Dataset root not found: {dataset_root_path}")

    batch_summary: Dict[str, Any] = {}

    for entry in sorted(dataset_root_path.iterdir()):
        if not entry.is_dir():
            continue
        if not entry.name.startswith("video_sample_"):
            continue

        batch_summary[entry.name] = rebuild_sample(
            sample_dir=str(entry),
            mode_names=mode_names,
            output_root=str(output_root_path),
            keep_h264=keep_h264,
        )

    output_root_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_root_path / "batch_rebuild_summary.json"
    save_json(summary_path, batch_summary)

    return batch_summary


if __name__ == "__main__":
    summary = rebuild_sample(
        sample_dir="dataset/video_sample_09",
        mode_names=["mode_A", "mode_B", "mode_C", "mode_D", "mode_E"],
        output_root="output",
        keep_h264=False,
    )

    print("=== Sample Rebuild Summary ===")
    for mode_name, mode_result in summary.items():
        status = "OK" if mode_result.get("success") else "FAIL"
        frag_count = mode_result.get("fragment_count")
        scan_mode = mode_result.get("scan_mode")
        print(f"{mode_name}: {status} | fragments={frag_count} | scan_mode={scan_mode}")
