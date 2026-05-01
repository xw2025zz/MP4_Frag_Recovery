#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DATASET_ROOT = Path("dataset")
BASELINE_ROOT = Path("baseline_outputs")
OUT_CSV = Path("baseline_outputs/baseline_evaluation_results.csv")

MODES = ["mode_A", "mode_B", "mode_C", "mode_D", "mode_E"]
TOOLS = ["foremost", "photorec"]
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".3gp", ".avi"}


def run_cmd(cmd: List[str]) -> Tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace"
    )
    return p.returncode, p.stdout, p.stderr


def ffprobe_json(path: Path) -> Optional[Dict[str, Any]]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path)
    ]
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        return None
    try:
        return json.loads(out)
    except Exception:
        return None


def get_video_stream(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            return s
    return None


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def load_ground_truth(sample_dir: Path) -> Dict[str, Any]:
    gt = {
        "duration": 0.0,
        "width": 0,
        "height": 0,
        "codec_name": "",
        "expected_frames": 0,
        "source": ""
    }

    ffprobe_path = sample_dir / "meta" / "ffprobe.json"

    if ffprobe_path.exists():
        try:
            data = json.loads(ffprobe_path.read_text(encoding="utf-8"))
            stream = get_video_stream(data) or {}
            fmt = data.get("format", {})

            gt["duration"] = safe_float(fmt.get("duration"))
            gt["width"] = safe_int(stream.get("width"))
            gt["height"] = safe_int(stream.get("height"))
            gt["codec_name"] = stream.get("codec_name", "") or ""
            gt["expected_frames"] = safe_int(stream.get("nb_frames"))
            gt["source"] = str(ffprobe_path)
            return gt
        except Exception:
            pass

    for p in [sample_dir / "meta" / "original.mp4", sample_dir / "original.mp4"]:
        if p.exists():
            data = ffprobe_json(p)
            if data:
                stream = get_video_stream(data) or {}
                fmt = data.get("format", {})

                gt["duration"] = safe_float(fmt.get("duration"))
                gt["width"] = safe_int(stream.get("width"))
                gt["height"] = safe_int(stream.get("height"))
                gt["codec_name"] = stream.get("codec_name", "") or ""
                gt["expected_frames"] = safe_int(stream.get("nb_frames"))
                gt["source"] = str(p)
                return gt

    return gt


def estimate_expected_frames(gt: Dict[str, Any]) -> int:
    if gt["expected_frames"] > 0:
        return gt["expected_frames"]

    duration = gt["duration"]
    if duration <= 0:
        return 0

    # fallback estimate, assuming 30 fps
    return int(round(duration * 30))


def read_boxes(path: Path) -> Dict[str, int]:
    try:
        data = path.read_bytes()
    except Exception:
        return {"ftyp": 0, "moov": 0, "mdat": 0}

    return {
        "ftyp": int(b"ftyp" in data),
        "moov": int(b"moov" in data),
        "mdat": int(b"mdat" in data),
    }


def structural_fidelity(path: Path) -> float:
    flags = read_boxes(path)
    score = flags["ftyp"] + flags["moov"] + flags["mdat"]
    return score / 3.0


def ffmpeg_decode_frames(path: Path) -> Dict[str, Any]:
    """
    Decode video to null output and extract the final decoded frame count
    from ffmpeg progress output.
    """
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-i", str(path),
        "-map", "0:v:0",
        "-f", "null",
        "-",
    ]

    rc, out, err = run_cmd(cmd)

    frames = 0

    # ffmpeg usually prints: frame=  123 fps=...
    matches = re.findall(r"frame=\s*(\d+)", err)
    if matches:
        frames = int(matches[-1])

    return {
        "returncode": rc,
        "decoded_frames": frames,
        "decodable": int(frames > 0),
        "ffmpeg_error": err.strip()[:500]
    }


def duration_similarity(gt_duration: float, cand_duration: float) -> float:
    if gt_duration <= 0 or cand_duration <= 0:
        return 0.0
    rel_err = abs(gt_duration - cand_duration) / gt_duration
    return max(0.0, 1.0 - rel_err)


def resolution_match(gt: Dict[str, Any], cand_stream: Dict[str, Any]) -> float:
    gt_w, gt_h = gt["width"], gt["height"]
    cand_w = safe_int(cand_stream.get("width"))
    cand_h = safe_int(cand_stream.get("height"))

    if gt_w <= 0 or gt_h <= 0 or cand_w <= 0 or cand_h <= 0:
        return 0.0

    return 1.0 if (gt_w == cand_w and gt_h == cand_h) else 0.0


def integrity_score(
    structural: float,
    playback: float,
    duration_sim: float,
    resolution_sim: float
) -> float:
    """
    Baseline integrity score.
    This is file-level, not fragment-level.
    """
    return (
        0.30 * structural +
        0.40 * playback +
        0.20 * duration_sim +
        0.10 * resolution_sim
    )


def find_baseline_candidates(sample_name: str, mode: str, tool: str) -> List[Path]:
    mode_dir = BASELINE_ROOT / sample_name / mode

    if tool == "foremost":
        d = mode_dir / "mp4"
        if not d.exists():
            return []
        return sorted(
            p for p in d.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )

    if tool == "photorec":
        files: List[Path] = []
        for d in mode_dir.glob("photorec*"):
            if d.is_dir():
                files.extend(
                    p for p in d.rglob("*")
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS
                )
        return sorted(files)

    return []


def evaluate_candidate(
    sample_dir: Path,
    mode: str,
    tool: str,
    rebuilt_path: Path,
    gt: Dict[str, Any]
) -> Dict[str, Any]:
    probe = ffprobe_json(rebuilt_path)
    container_readable = int(probe is not None)

    cand_duration = 0.0
    cand_width = 0
    cand_height = 0
    cand_codec = ""

    duration_sim = 0.0
    resolution_sim = 0.0

    if probe:
        stream = get_video_stream(probe) or {}
        fmt = probe.get("format", {})

        cand_duration = safe_float(fmt.get("duration"))
        cand_width = safe_int(stream.get("width"))
        cand_height = safe_int(stream.get("height"))
        cand_codec = stream.get("codec_name", "") or ""

        duration_sim = duration_similarity(gt["duration"], cand_duration)
        resolution_sim = resolution_match(gt, stream)

    decode = ffmpeg_decode_frames(rebuilt_path)

    expected_frames = estimate_expected_frames(gt)
    decoded_frames = decode["decoded_frames"]

    if expected_frames > 0:
        playback_integrity = min(1.0, decoded_frames / expected_frames)
    else:
        playback_integrity = 0.0

    structural = structural_fidelity(rebuilt_path)

    score = integrity_score(
        structural=structural,
        playback=playback_integrity,
        duration_sim=duration_sim,
        resolution_sim=resolution_sim
    )

    return {
        "sample": sample_dir.name,
        "mode": mode,
        "tool": tool,
        "rebuilt_path": str(rebuilt_path),

        # baseline cannot fairly compute fragment-level metrics
        "fragment_count_gt": "",
        "fragment_count_pred": "",
        "matched_gt_fragments": "",
        "TP": "",
        "FP": "",
        "FN": "",
        "TN": "",
        "precision": "",
        "recall": "",
        "specificity": "",
        "f1_score": "",
        "fragment_sequence_accuracy": "",

        # file-level evaluation
        "container_readable": container_readable,
        "decodable": decode["decodable"],
        "structural_reconstruction_fidelity": round(structural, 6),
        "playback_integrity": round(playback_integrity, 6),
        "integrity_score": round(score, 6),

        # supporting evidence
        "gt_duration": round(gt["duration"], 6),
        "rebuilt_duration": round(cand_duration, 6),
        "duration_similarity": round(duration_sim, 6),
        "gt_width": gt["width"],
        "gt_height": gt["height"],
        "rebuilt_width": cand_width,
        "rebuilt_height": cand_height,
        "resolution_match": round(resolution_sim, 6),
        "gt_codec": gt["codec_name"],
        "rebuilt_codec": cand_codec,
        "expected_frames": expected_frames,
        "decoded_frames": decoded_frames,
        "ffmpeg_returncode": decode["returncode"],
    }


def evaluate_one_tool(sample_dir: Path, mode: str, tool: str) -> Optional[Dict[str, Any]]:
    gt = load_ground_truth(sample_dir)
    candidates = find_baseline_candidates(sample_dir.name, mode, tool)

    if not candidates:
        return {
            "sample": sample_dir.name,
            "mode": mode,
            "tool": tool,
            "rebuilt_path": "",
            "fragment_count_gt": "",
            "fragment_count_pred": "",
            "matched_gt_fragments": "",
            "TP": "",
            "FP": "",
            "FN": "",
            "TN": "",
            "precision": "",
            "recall": "",
            "specificity": "",
            "f1_score": "",
            "fragment_sequence_accuracy": "",
            "container_readable": 0,
            "decodable": 0,
            "structural_reconstruction_fidelity": 0.0,
            "playback_integrity": 0.0,
            "integrity_score": 0.0,
            "gt_duration": round(gt["duration"], 6),
            "rebuilt_duration": 0.0,
            "duration_similarity": 0.0,
            "gt_width": gt["width"],
            "gt_height": gt["height"],
            "rebuilt_width": 0,
            "rebuilt_height": 0,
            "resolution_match": 0.0,
            "gt_codec": gt["codec_name"],
            "rebuilt_codec": "",
            "expected_frames": estimate_expected_frames(gt),
            "decoded_frames": 0,
            "ffmpeg_returncode": "",
        }

    evaluated = [
        evaluate_candidate(sample_dir, mode, tool, cand, gt)
        for cand in candidates
    ]

    # Choose the best recovered file for this tool/sample/mode
    best = max(
        evaluated,
        key=lambda r: (
            r["integrity_score"],
            r["playback_integrity"],
            r["structural_reconstruction_fidelity"]
        )
    )

    return best


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for sample_dir in sorted(DATASET_ROOT.glob("video_sample_*")):
        if not sample_dir.is_dir():
            continue

        for mode in MODES:
            print(f"[RUN] {sample_dir.name} {mode}")

            for tool in TOOLS:
                row = evaluate_one_tool(sample_dir, mode, tool)
                if row:
                    rows.append(row)

    fieldnames = [
        "sample", "mode", "tool", "rebuilt_path",

        "fragment_count_gt",
        "fragment_count_pred",
        "matched_gt_fragments",
        "TP", "FP", "FN", "TN",
        "precision", "recall", "specificity", "f1_score",
        "fragment_sequence_accuracy",

        "container_readable",
        "decodable",
        "structural_reconstruction_fidelity",
        "playback_integrity",
        "integrity_score",

        "gt_duration",
        "rebuilt_duration",
        "duration_similarity",
        "gt_width", "gt_height",
        "rebuilt_width", "rebuilt_height",
        "resolution_match",
        "gt_codec", "rebuilt_codec",
        "expected_frames", "decoded_frames",
        "ffmpeg_returncode",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] baseline evaluation saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()
