#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


VIDEO_EXTS = {".mp4", ".mov", ".3gp", ".m4v", ".avi", ".h264"}


def run_cmd(cmd: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def ffprobe_info(path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        return {"ok": False, "error": err.strip()}
    try:
        data = json.loads(out)
        return {"ok": True, "data": data}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def get_video_stream(ffprobe_json: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for s in ffprobe_json.get("streams", []):
        if s.get("codec_type") == "video":
            return s
    return None


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def load_ground_truth(sample_dir: Path) -> Dict[str, Any]:
    """
    Reads GT from sample_dir/meta/ffprobe.json if available.
    Falls back to original.mp4 if present.
    """
    gt: Dict[str, Any] = {
        "duration": 0.0,
        "width": 0,
        "height": 0,
        "codec_name": "",
        "source_path": "",
    }

    ffprobe_json_path = sample_dir / "meta" / "ffprobe.json"
    if ffprobe_json_path.exists():
        try:
            data = json.loads(ffprobe_json_path.read_text(encoding="utf-8"))
            stream = get_video_stream(data) or {}
            fmt = data.get("format", {})
            gt["duration"] = safe_float(fmt.get("duration", 0.0))
            gt["width"] = int(stream.get("width", 0) or 0)
            gt["height"] = int(stream.get("height", 0) or 0)
            gt["codec_name"] = stream.get("codec_name", "") or ""
            gt["source_path"] = str(ffprobe_json_path)
            return gt
        except Exception:
            pass

    for c in [sample_dir / "meta" / "original.mp4", sample_dir / "original.mp4"]:
        if c.exists():
            info = ffprobe_info(c)
            if info["ok"]:
                data = info["data"]
                stream = get_video_stream(data) or {}
                fmt = data.get("format", {})
                gt["duration"] = safe_float(fmt.get("duration", 0.0))
                gt["width"] = int(stream.get("width", 0) or 0)
                gt["height"] = int(stream.get("height", 0) or 0)
                gt["codec_name"] = stream.get("codec_name", "") or ""
                gt["source_path"] = str(c)
                return gt

    return gt


def box_flags(path: Path) -> Dict[str, int]:
    try:
        data = path.read_bytes()
    except Exception:
        return {"ftyp": 0, "moov": 0, "mdat": 0}
    return {
        "ftyp": int(b"ftyp" in data),
        "moov": int(b"moov" in data),
        "mdat": int(b"mdat" in data),
    }


def duration_similarity(gt_duration: float, cand_duration: float) -> float:
    if gt_duration <= 0 or cand_duration <= 0:
        return 0.0
    rel_err = abs(gt_duration - cand_duration) / gt_duration
    return max(0.0, 1.0 - rel_err)


def resolution_match(gt_w: int, gt_h: int, cand_w: int, cand_h: int) -> float:
    if gt_w <= 0 or gt_h <= 0 or cand_w <= 0 or cand_h <= 0:
        return 0.0
    return 1.0 if (gt_w == cand_w and gt_h == cand_h) else 0.0


def decodable_ratio_from_ffprobe(data: Dict[str, Any], gt_duration: float) -> float:
    fmt = data.get("format", {})
    cand_duration = safe_float(fmt.get("duration", 0.0))
    if gt_duration <= 0:
        return 1.0 if cand_duration > 0 else 0.0
    if cand_duration <= 0:
        return 0.0
    return min(1.0, cand_duration / gt_duration)


def overall_score(dec_ratio: float, dur_sim: float, res_match: float, box_score_norm: float) -> float:
    return (
        0.45 * dec_ratio +
        0.25 * dur_sim +
        0.10 * res_match +
        0.20 * box_score_norm
    )


def find_tool_candidates(baseline_root: Path, sample_name: str, mode_name: str, tool_name: str) -> List[Path]:
    """
    Actual layout:
      PhotoRec -> baseline_outputs/video_sample_09/mode_B/photorec.1/...
      Foremost -> baseline_outputs/video_sample_09/mode_B/mp4/...
    """
    mode_root = baseline_root / sample_name / mode_name
    out: List[Path] = []

    if tool_name == "photorec":
        # match photorec, photorec.1, photorec.2 ...
        for d in mode_root.glob("photorec*"):
            if d.is_dir():
                for p in d.rglob("*"):
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                        out.append(p)

    elif tool_name == "foremost":
        d = mode_root / "mp4"
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    out.append(p)

    return sorted(out)


def evaluate_tool(sample_dir: Path, baseline_root: Path, mode_name: str, tool_name: str) -> Dict[str, Any]:
    gt = load_ground_truth(sample_dir)
    sample_name = sample_dir.name
    candidates = find_tool_candidates(baseline_root, sample_name, mode_name, tool_name)

    result: Dict[str, Any] = {
        "sample": sample_name,
        "mode": mode_name,
        "tool": tool_name,
        "gt_source": gt["source_path"],
        "gt_duration": round(gt["duration"], 4),
        "gt_width": gt["width"],
        "gt_height": gt["height"],
        "best_file": "",
        "playable": 0,
        "best_decodable_ratio": 0.0,
        "best_duration_similarity": 0.0,
        "best_resolution_match": 0.0,
        "best_box_ftyp": 0,
        "best_box_moov": 0,
        "best_box_mdat": 0,
        "best_box_score": 0,
        "best_overall_score": 0.0,
    }

    best_score = -1.0

    for cand in candidates:
        probe = ffprobe_info(cand)
        playable = 1 if probe["ok"] else 0

        if playable:
            data = probe["data"]
            stream = get_video_stream(data) or {}
            fmt = data.get("format", {})
            cand_duration = safe_float(fmt.get("duration", 0.0))
            cand_w = int(stream.get("width", 0) or 0)
            cand_h = int(stream.get("height", 0) or 0)

            dec_ratio = decodable_ratio_from_ffprobe(data, gt["duration"])
            dur_sim = duration_similarity(gt["duration"], cand_duration)
            res_sim = resolution_match(gt["width"], gt["height"], cand_w, cand_h)
        else:
            dec_ratio = 0.0
            dur_sim = 0.0
            res_sim = 0.0

        flags = box_flags(cand)
        b_score = flags["ftyp"] + flags["moov"] + flags["mdat"]
        b_norm = b_score / 3.0

        total = overall_score(dec_ratio, dur_sim, res_sim, b_norm)

        if total > best_score:
            best_score = total
            result["best_file"] = str(cand)
            result["playable"] = playable
            result["best_decodable_ratio"] = round(dec_ratio, 4)
            result["best_duration_similarity"] = round(dur_sim, 4)
            result["best_resolution_match"] = round(res_sim, 4)
            result["best_box_ftyp"] = flags["ftyp"]
            result["best_box_moov"] = flags["moov"]
            result["best_box_mdat"] = flags["mdat"]
            result["best_box_score"] = b_score
            result["best_overall_score"] = round(total, 4)

    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate PhotoRec and Foremost outputs uniformly.")
    parser.add_argument("sample_dir", help="e.g. /root/mp4_frag_recovery/dataset/video_sample_09")
    parser.add_argument("--baseline-root", default="/root/mp4_frag_recovery/baseline_outputs")
    parser.add_argument("--tools", nargs="+", default=["photorec", "foremost"])
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    baseline_root = Path(args.baseline_root)
    sample_name = sample_dir.name

    out_csv = Path(args.out_csv) if args.out_csv else baseline_root / sample_name / "baseline_eval.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for mode_dir in sorted(sample_dir.glob("mode_*")):
        if not mode_dir.is_dir():
            continue
        mode_name = mode_dir.name
        for tool in args.tools:
            rows.append(
                evaluate_tool(
                    sample_dir=sample_dir,
                    baseline_root=baseline_root,
                    mode_name=mode_name,
                    tool_name=tool,
                )
            )

    fieldnames = [
        "sample", "mode", "tool",
        "gt_source", "gt_duration", "gt_width", "gt_height",
        "best_file", "playable",
        "best_decodable_ratio", "best_duration_similarity",
        "best_resolution_match",
        "best_box_ftyp", "best_box_moov", "best_box_mdat",
        "best_box_score", "best_overall_score",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Wrote CSV to: {out_csv}")


if __name__ == "__main__":
    main()
