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


def ffmpeg_decode_test(path: Path) -> Dict[str, Any]:
    """
    True decoding test.
    Success only if ffmpeg can decode the primary video stream to null output.
    """
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", str(path),
        "-map", "0:v:0",
        "-f", "null",
        "-"
    ]
    rc, out, err = run_cmd(cmd)
    return {
        "ok": rc == 0,
        "error": err.strip(),
    }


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


def decodable_ratio_from_ffmpeg(decode_ok: bool) -> float:
    return 1.0 if decode_ok else 0.0


def overall_score(dec_ratio: float, dur_sim: float, res_match: float, box_score_norm: float) -> float:
    """
    Final scoring:
    - decoding is the strongest criterion
    - structure is necessary but not sufficient
    """
    return (
        0.50 * dec_ratio +
        0.20 * box_score_norm +
        0.20 * dur_sim +
        0.10 * res_match
    )


def find_candidates_for_tool(
    sample_name: str,
    mode_name: str,
    tool_name: str,
    baseline_root: Path,
    proposed_root: Path,
) -> List[Path]:
    """
    Actual layout:
      PhotoRec -> baseline_outputs/video_sample_09/mode_B/photorec.1/...
      Foremost -> baseline_outputs/video_sample_09/mode_B/mp4/...
      Proposed -> output/video_sample_09/mode_B/...
    """
    out: List[Path] = []

    if tool_name == "photorec":
        mode_root = baseline_root / sample_name / mode_name
        for d in mode_root.glob("photorec*"):
            if d.is_dir():
                for p in d.rglob("*"):
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                        out.append(p)

    elif tool_name == "foremost":
        d = baseline_root / sample_name / mode_name / "mp4"
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    out.append(p)

    elif tool_name == "proposed":
        d = proposed_root / sample_name / mode_name
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    out.append(p)

    return sorted(out)


def evaluate_tool(
    sample_dir: Path,
    mode_name: str,
    tool_name: str,
    baseline_root: Path,
    proposed_root: Path,
) -> Dict[str, Any]:
    gt = load_ground_truth(sample_dir)
    sample_name = sample_dir.name
    candidates = find_candidates_for_tool(sample_name, mode_name, tool_name, baseline_root, proposed_root)

    result: Dict[str, Any] = {
        "sample": sample_name,
        "mode": mode_name,
        "tool": tool_name,
        "gt_source": gt["source_path"],
        "gt_duration": round(gt["duration"], 4),
        "gt_width": gt["width"],
        "gt_height": gt["height"],
        "best_file": "",
        "container_readable": 0,
        "decodable": 0,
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
        # Layer 1: structural validity
        flags = box_flags(cand)
        b_score = flags["ftyp"] + flags["moov"] + flags["mdat"]
        b_norm = b_score / 3.0

        # Layer 2: container readability
        probe = ffprobe_info(cand)
        container_readable = 1 if probe["ok"] else 0

        cand_duration = 0.0
        cand_w = 0
        cand_h = 0

        if probe["ok"]:
            data = probe["data"]
            stream = get_video_stream(data) or {}
            fmt = data.get("format", {})
            cand_duration = safe_float(fmt.get("duration", 0.0))
            cand_w = int(stream.get("width", 0) or 0)
            cand_h = int(stream.get("height", 0) or 0)

        # Layer 3: true decoding
        decode = ffmpeg_decode_test(cand)
        decodable = 1 if decode["ok"] else 0
        dec_ratio = decodable_ratio_from_ffmpeg(decode["ok"])

        dur_sim = duration_similarity(gt["duration"], cand_duration)
        res_sim = resolution_match(gt["width"], gt["height"], cand_w, cand_h)

        total = overall_score(dec_ratio, dur_sim, res_sim, b_norm)

        if total > best_score:
            best_score = total
            result["best_file"] = str(cand)
            result["container_readable"] = container_readable
            result["decodable"] = decodable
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

    parser = argparse.ArgumentParser(description="Evaluate proposed, PhotoRec, and Foremost uniformly.")
    parser.add_argument("sample_dir", help="e.g. /root/mp4_frag_recovery/dataset/video_sample_09")
    parser.add_argument("--baseline-root", default="/root/mp4_frag_recovery/baseline_outputs")
    parser.add_argument("--proposed-root", default="/root/mp4_frag_recovery/output")
    parser.add_argument("--tools", nargs="+", default=["proposed", "photorec", "foremost"])
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    baseline_root = Path(args.baseline_root)
    proposed_root = Path(args.proposed_root)
    sample_name = sample_dir.name

    out_csv = Path(args.out_csv) if args.out_csv else baseline_root / sample_name / "all_tools_eval.csv"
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
                    mode_name=mode_name,
                    tool_name=tool,
                    baseline_root=baseline_root,
                    proposed_root=proposed_root,
                )
            )

    fieldnames = [
        "sample", "mode", "tool",
        "gt_source", "gt_duration", "gt_width", "gt_height",
        "best_file", "container_readable", "decodable",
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
