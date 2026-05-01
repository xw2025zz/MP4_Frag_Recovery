#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiment.py

Batch runner for fragmented MP4 reconstruction experiments.

What it does
------------
1. Recursively finds .dd images under a dataset root.
2. Runs the existing rebuilder script on each image.
3. Extracts original/reference metadata where available.
4. Performs three-layer validation on the rebuilt MP4:
   - L1: structure/container sanity
   - L2: decoding feasibility
   - L3: frame-level completeness (decoded/expected frame ratio)
5. Writes a CSV summary suitable for tables/plots.

Expected dataset layout (flexible)
----------------------------------
dataset/
  video_sample_01/
    metadata.json                  # optional but preferred
    original.mp4                   # optional fallback
    meta/
      ffprobe.json                 # optional fallback
    mode_A/
      xxx.dd
      mapping.json                 # optional
    mode_B/
      xxx.dd
      mapping.json                 # optional

Usage examples
--------------
python run_experiment.py \
  --dataset-root dataset \
  --output-root output \
  --csv-path output/experiment_results.csv

python run_experiment.py \
  --dataset-root dataset/video_sample_09 \
  --output-root output \
  --csv-path output/video_sample_09.csv \
  --rebuilder recovery/mp4_rebuilder.py \
  --frame-threshold 0.95
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# -----------------------------
# Data containers
# -----------------------------

@dataclass
class ReferenceStats:
    codec: str = ""
    original_size_bytes: int = 0
    expected_frames: Optional[int] = None
    fps: Optional[float] = None
    duration: Optional[float] = None
    source_file: str = ""


@dataclass
class ExperimentRow:
    sample_id: str
    level: str
    codec: str
    original_size: str
    fragment_count: str
    noise_ratio: str
    L1_pass: str
    L2_pass: str
    L3_pass: str
    decoded_expected_frames: str
    recovery_time: str
    rebuilt_file: str
    notes: str


# -----------------------------
# Utility helpers
# -----------------------------

def run_cmd(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    """Run a subprocess and capture text output safely."""
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def human_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return ""
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size_bytes)
    idx = 0
    while value >= 1024 and idx < len(units) - 1:
        value /= 1024.0
        idx += 1
    if idx == 0:
        return f"{int(value)}{units[idx]}"
    return f"{value:.1f}{units[idx]}"


def safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def discover_dd_files(dataset_root: Path) -> List[Path]:
    return sorted(dataset_root.rglob("*.dd"))


def infer_mode_letter(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for p in parts:
        m = re.fullmatch(r"mode_([a-e])", p)
        if m:
            return m.group(1).upper()
    m = re.search(r"(?:^|[_-])mode[_-]?([A-E])(?:[_-]|$)", path.name, re.IGNORECASE)
    return m.group(1).upper() if m else ""


def infer_sample_root(dd_path: Path, dataset_root: Path) -> Path:
    """
    Best-effort inference of the sample root.
    Example: dataset/video_sample_01/mode_A/file.dd -> dataset/video_sample_01
    """
    for parent in dd_path.parents:
        if parent == dataset_root:
            break
        if re.fullmatch(r"mode_[A-E]", parent.name, re.IGNORECASE):
            return parent.parent
    return dd_path.parent


def infer_sample_id(dd_path: Path, dataset_root: Path) -> str:
    sample_root = infer_sample_root(dd_path, dataset_root)
    mode = infer_mode_letter(dd_path)
    stem = dd_path.stem
    sample_match = re.search(r"(\d+)", sample_root.name)
    rep = infer_rep_from_name(stem)
    if sample_match:
        return f"{sample_match.group(1).zfill(3)}_{mode}_{rep}"
    return f"{sample_root.name}_{mode}_{rep}"


def infer_rep_from_name(name: str) -> str:
    """Try to infer repeat index from filename; fallback to 1."""
    patterns = [
        r"(?:seed|rep|run)[_-]?(\d+)",
        r"_(\d+)$",
    ]
    for pat in patterns:
        m = re.search(pat, name, re.IGNORECASE)
        if m:
            return m.group(1)
    return "1"


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(float(value))
    except Exception:
        return None


def _int_or_zero(value: Any) -> int:
    try:
        return int(float(value))
    except Exception:
        return 0


def _parse_fps(value: Any) -> Optional[float]:
    if value in (None, "", "0/0"):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    if "/" in text:
        try:
            num, den = text.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f != 0 else None
        except Exception:
            return None
    try:
        return float(text)
    except Exception:
        return None


def normalize_codec_name(codec: str) -> str:
    if not codec:
        return ""
    c = codec.strip().lower()
    mapping = {
        "h264": "H.264",
        "avc": "H.264",
        "hevc": "H.265",
        "h265": "H.265",
        "mpeg4": "MPEG-4",
        "vp9": "VP9",
        "av1": "AV1",
    }
    return mapping.get(c, codec.upper())


# -----------------------------
# Reference metadata extraction
# -----------------------------

def _find_video_stream(streams: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for s in streams:
        if str(s.get("codec_type", "")).lower() == "video":
            return s
    return None


def ffprobe_json(mp4_path: Path) -> Optional[Dict[str, Any]]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-count_frames",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(mp4_path),
    ]
    proc = run_cmd(cmd, timeout=120)
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except Exception:
        return None


def load_reference_stats(sample_root: Path) -> ReferenceStats:
    """Load original/reference information from metadata.json, ffprobe.json, or original.mp4."""
    stats = ReferenceStats()

    metadata_json = sample_root / "metadata.json"
    meta_ffprobe = sample_root / "meta" / "ffprobe.json"
    original_mp4 = first_existing([
        sample_root / "original.mp4",
        sample_root / "source.mp4",
        sample_root / "input.mp4",
    ])

    # 1) metadata.json
    meta = safe_json_load(metadata_json)
    if meta:
        stats.source_file = str(metadata_json)
        stats.original_size_bytes = int(
            meta.get("file_size")
            or meta.get("original_size")
            or meta.get("size")
            or 0
        )

        streams = meta.get("streams") or meta.get("ffprobe", {}).get("streams") or []
        fmt = meta.get("format") or meta.get("ffprobe", {}).get("format") or {}
        video_stream = _find_video_stream(streams)

        if video_stream:
            stats.codec = str(video_stream.get("codec_name") or "")
            stats.expected_frames = _int_or_none(
                video_stream.get("nb_frames")
                or video_stream.get("nb_read_frames")
                or video_stream.get("frame_count")
            )
            stats.fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))

        stats.duration = _float_or_none(fmt.get("duration") or meta.get("duration"))

    # 2) meta/ffprobe.json fallback
    if (not stats.codec or stats.expected_frames is None or stats.original_size_bytes == 0) and meta_ffprobe.exists():
        ffj = safe_json_load(meta_ffprobe)
        if ffj:
            stats.source_file = stats.source_file or str(meta_ffprobe)
            streams = ffj.get("streams", [])
            fmt = ffj.get("format", {})
            video_stream = _find_video_stream(streams)

            if video_stream:
                stats.codec = stats.codec or str(video_stream.get("codec_name") or "")
                if stats.expected_frames is None:
                    stats.expected_frames = _int_or_none(
                        video_stream.get("nb_frames") or video_stream.get("nb_read_frames")
                    )
                if stats.fps is None:
                    stats.fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))

            if stats.duration is None:
                stats.duration = _float_or_none(fmt.get("duration"))
            if stats.original_size_bytes == 0:
                stats.original_size_bytes = _int_or_zero(fmt.get("size"))

    # 3) original mp4 fallback
    if original_mp4 and (not stats.codec or stats.expected_frames is None or stats.original_size_bytes == 0):
        fp = ffprobe_json(original_mp4)
        if fp:
            stats.source_file = stats.source_file or str(original_mp4)
            streams = fp.get("streams", [])
            fmt = fp.get("format", {})
            video_stream = _find_video_stream(streams)

            if video_stream:
                stats.codec = stats.codec or str(video_stream.get("codec_name") or "")
                if stats.expected_frames is None:
                    stats.expected_frames = _int_or_none(
                        video_stream.get("nb_frames") or video_stream.get("nb_read_frames")
                    )
                if stats.fps is None:
                    stats.fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))

            if stats.duration is None:
                stats.duration = _float_or_none(fmt.get("duration"))
            if stats.original_size_bytes == 0:
                stats.original_size_bytes = _int_or_zero(fmt.get("size"))

    # Final estimate if frame count missing but fps and duration exist
    if stats.expected_frames is None and stats.fps and stats.duration:
        stats.expected_frames = int(round(stats.fps * stats.duration))

    stats.codec = normalize_codec_name(stats.codec)
    return stats


# -----------------------------
# Mapping / fragment stats
# -----------------------------

def parse_mapping_stats(mapping: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """
    Parse current mapping.json structure.

    Expected structure:
    {
      "mode": "C",
      "pool_size": ...,
      "fragments": [
        {
          "fragment_id": "...",
          "is_noise": false,
          "is_metadata": true/false(optional),
          "size": ...
        },
        ...
      ]
    }

    Returns:
      fragment_count: count of non-noise, non-metadata fragments
      noise_ratio_str: formatted percentage string, e.g. "5.00%"
    """
    items = mapping.get("fragments")
    if not isinstance(items, list) or not items:
        return None, None

    # Fragment count = real video fragments only
    fragment_count = sum(
        1
        for item in items
        if not item.get("is_noise", False) and not item.get("is_metadata", False)
    )

    total_size = sum(_int_or_zero(item.get("size")) for item in items)
    noise_size = sum(_int_or_zero(item.get("size")) for item in items if item.get("is_noise", False))

    if total_size > 0:
        noise_ratio = noise_size / total_size
        noise_ratio_str = f"{noise_ratio * 100:.2f}%"
    else:
        noise_ratio_str = ""

    return fragment_count, noise_ratio_str


def load_fragment_stats(mode_dir: Path, mode_letter: str) -> Tuple[str, str]:
    """
    Return (fragment_count, noise_ratio) as strings.
    Prefers mapping.json if present; otherwise uses conservative defaults.
    """
    mapping_path = mode_dir / "mapping.json"
    mapping = safe_json_load(mapping_path) if mapping_path.exists() else None

    if mapping:
        fragment_count, noise_ratio = parse_mapping_stats(mapping)
        return (
            str(fragment_count) if fragment_count is not None else "",
            noise_ratio if noise_ratio else "",
        )

    defaults = {
        "A": ("1", "0.00%"),
        "B": ("", ""),
        "C": ("", ""),
        "D": ("", ""),
        "E": ("", ""),
    }
    return defaults.get(mode_letter, ("", ""))


# -----------------------------
# Rebuilder integration
# -----------------------------

def summarize_note(text: str, max_len: int = 160) -> str:
    if not text:
        return ""
    lowered = text.lower()
    preferred = [
        "moov atom not found",
        "invalid data found when processing input",
        "non monotonically increasing dts",
        "missing picture in access unit",
        "non-existing pps",
        "error",
        "warn",
    ]
    for token in preferred:
        idx = lowered.find(token)
        if idx >= 0:
            snippet = text[idx: idx + max_len].replace("\n", " ").strip()
            return snippet[:max_len]
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:max_len]
    return ""


def _extract_rebuilt_path_from_log(text: str) -> Optional[str]:
    patterns = [
        r"Rebuilt MP4:\s*(.+\.mp4)",
        r"output_mp4['\"]?\s*[:=]\s*['\"]([^'\"]+\.mp4)['\"]",
        r"(/[^\s]+\.mp4)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).strip()
    return None


def run_rebuilder(
    dd_path: Path,
    output_root: Path,
    rebuilder: Path,
    python_exec: str,
    disable_feedback: bool = False,
    timeout: int = 600,
) -> Tuple[Optional[Path], str, float]:
    """
    Returns (rebuilt_mp4_path, note, runtime_seconds)
    """
    output_root.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    cmd = [python_exec, str(rebuilder), str(dd_path), str(output_root)]
    if disable_feedback:
        cmd.append("--disable-feedback")
    proc = run_cmd(cmd, timeout=timeout)
    end_time = time.time()
    runtime = end_time - start_time

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    path = _extract_rebuilt_path_from_log(combined)

    if path and Path(path).exists():
        return Path(path), summarize_note(combined), runtime

    mp4s = sorted(output_root.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if mp4s:
        return mp4s[0], summarize_note(combined), runtime

    note = summarize_note(combined) or f"rebuilder failed (rc={proc.returncode})"
    return None, note, runtime


# -----------------------------
# Validation layer
# -----------------------------

def validate_l1_structure(mp4_path: Path) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    L1: basic structural/container validation.
    Criteria:
      - file exists and non-empty
      - recognizable MP4 structure (ftyp + moov + mdat in bytes)
      - ffprobe can parse container format
    """
    if not mp4_path.exists() or mp4_path.stat().st_size == 0:
        return False, "empty rebuilt file", None

    try:
        data = mp4_path.read_bytes()
    except Exception as e:
        return False, f"read error: {e}", None

    has_ftyp = b"ftyp" in data[:4096]
    has_moov = b"moov" in data
    has_mdat = b"mdat" in data

    ffj = ffprobe_json(mp4_path)
    ffprobe_ok = ffj is not None and bool(ffj.get("format"))

    if has_ftyp and has_moov and has_mdat and ffprobe_ok:
        return True, "", ffj

    reasons = []
    if not has_ftyp:
        reasons.append("ftyp missing")
    if not has_moov:
        reasons.append("moov missing")
    if not has_mdat:
        reasons.append("mdat missing")
    if not ffprobe_ok:
        reasons.append("ffprobe parse failed")
    return False, "; ".join(reasons), ffj


def validate_l2_decode(mp4_path: Path) -> Tuple[bool, str]:
    """
    L2: decoding feasibility.
    Uses ffmpeg null output decode. Passes when ffmpeg returns 0.
    """
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", str(mp4_path),
        "-map", "0:v:0",
        "-f", "null",
        "-",
        "-y",
    ]
    proc = run_cmd(cmd, timeout=300)
    if proc.returncode == 0:
        return True, ""
    note = summarize_note(proc.stderr or proc.stdout)
    return False, note or f"ffmpeg decode failed (rc={proc.returncode})"


def decoded_frame_count_from_ffprobe(ffj: Optional[Dict[str, Any]]) -> Optional[int]:
    if not ffj:
        return None
    video_stream = _find_video_stream(ffj.get("streams", []))
    if not video_stream:
        return None
    return _int_or_none(video_stream.get("nb_read_frames") or video_stream.get("nb_frames"))


def validate_l3_frame_level(
    rebuilt_ffprobe: Optional[Dict[str, Any]],
    expected_frames: Optional[int],
    frame_threshold: float,
) -> Tuple[bool, str, Optional[int]]:
    """
    L3: frame-level completeness / consistency.
    Pass if decoded_frames / expected_frames >= frame_threshold.
    """
    decoded = decoded_frame_count_from_ffprobe(rebuilt_ffprobe)
    if decoded is None:
        return False, "decoded frame count unavailable", None
    if expected_frames is None or expected_frames <= 0:
        return False, "expected frame count unavailable", decoded

    ratio = decoded / expected_frames
    if ratio >= frame_threshold:
        return True, "", decoded
    return False, f"frame ratio {ratio:.3f} < {frame_threshold:.2f}", decoded


# -----------------------------
# Main runner
# -----------------------------

def process_one(
    dd_path: Path,
    dataset_root: Path,
    output_root: Path,
    rebuilder: Path,
    python_exec: str,
    frame_threshold: float,
    disable_feedback: bool = False,
) -> ExperimentRow:
    mode_letter = infer_mode_letter(dd_path)
    sample_root = infer_sample_root(dd_path, dataset_root)
    sample_id = infer_sample_id(dd_path, dataset_root)
    mode_dir = dd_path.parent

    ref = load_reference_stats(sample_root)
    fragment_count, noise_ratio = load_fragment_stats(mode_dir, mode_letter)

    rebuilt_mp4, note, runtime = run_rebuilder(
        dd_path=dd_path,
        output_root=output_root,
        rebuilder=rebuilder,
        python_exec=python_exec,
        disable_feedback=disable_feedback,
    )

    # Defaults on failure
    l1 = l2 = l3 = "N"
    frames_str = "-"
    rebuilt_path_str = ""
    recovery_time_str = f"{runtime:.3f}"

    if rebuilt_mp4:
        rebuilt_path_str = str(rebuilt_mp4)

        l1_ok, l1_note, ffj = validate_l1_structure(rebuilt_mp4)
        l1 = "Y" if l1_ok else "N"
        if l1_note and not note:
            note = l1_note

        l2_ok, l2_note = validate_l2_decode(rebuilt_mp4)
        l2 = "Y" if l2_ok else "N"
        if l2_note and (not note or l1_ok):
            note = l2_note

        l3_ok, l3_note, decoded_frames = validate_l3_frame_level(
            rebuilt_ffprobe=ffj,
            expected_frames=ref.expected_frames,
            frame_threshold=frame_threshold,
        )
        l3 = "Y" if l3_ok else "N"
        if l3_note and (not note or (l1_ok and l2_ok)):
            note = l3_note

        expected_str = str(ref.expected_frames) if ref.expected_frames is not None else "?"
        decoded_str = str(decoded_frames) if decoded_frames is not None else "?"
        frames_str = f"{decoded_str}/{expected_str}"

    return ExperimentRow(
        sample_id=sample_id,
        level=mode_letter,
        codec=ref.codec,
        original_size=human_size(ref.original_size_bytes),
        fragment_count=fragment_count,
        noise_ratio=noise_ratio,
        L1_pass=l1,
        L2_pass=l2,
        L3_pass=l3,
        decoded_expected_frames=frames_str,
        recovery_time=recovery_time_str,
        rebuilt_file=rebuilt_path_str,
        notes=note or "-",
    )


def write_csv(rows: List[ExperimentRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Sample_ID",
            "Level",
            "Codec",
            "Original_Size",
            "Fragment_Count",
            "Noise_Ratio",
            "L1_Pass",
            "L2_Pass",
            "L3_Pass",
            "Decoded_Frames/Expected_Frames",
            "Recovery_Time_s",
            "Rebuilt_File",
            "Notes",
        ])
        for r in rows:
            writer.writerow([
                r.sample_id,
                r.level,
                r.codec,
                r.original_size,
                r.fragment_count,
                r.noise_ratio,
                r.L1_pass,
                r.L2_pass,
                r.L3_pass,
                r.decoded_expected_frames,
                r.recovery_time,
                r.rebuilt_file,
                r.notes,
            ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fragmented MP4 reconstruction experiments and export CSV.")
    parser.add_argument("--dataset-root", required=True, type=Path, help="Root directory containing .dd files.")
    parser.add_argument("--output-root", required=True, type=Path, help="Where rebuilt MP4 files will be written.")
    parser.add_argument("--csv-path", required=True, type=Path, help="Output CSV summary path.")
    parser.add_argument(
        "--rebuilder",
        type=Path,
        default=Path("recovery/mp4_rebuilder.py"),
        help="Path to existing mp4_rebuilder.py",
    )
    parser.add_argument("--disable-feedback", action="store_true")
    parser.add_argument(
        "--python-exec",
        default=sys.executable,
        help="Python interpreter used to invoke the rebuilder (default: current interpreter).",
    )
    parser.add_argument(
        "--frame-threshold",
        type=float,
        default=0.95,
        help="L3 pass threshold for decoded_frames / expected_frames (default: 0.95).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of .dd files to process (0 = all).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.dataset_root.exists():
        print(f"[ERROR] dataset root not found: {args.dataset_root}", file=sys.stderr)
        return 1
    if not args.rebuilder.exists():
        print(f"[ERROR] rebuilder not found: {args.rebuilder}", file=sys.stderr)
        return 1

    dd_files = discover_dd_files(args.dataset_root)
    if args.limit > 0:
        dd_files = dd_files[:args.limit]

    if not dd_files:
        print(f"[ERROR] no .dd files found under: {args.dataset_root}", file=sys.stderr)
        return 1

    rows: List[ExperimentRow] = []
    total = len(dd_files)
    print(f"[INFO] found {total} disk images")

    for idx, dd_path in enumerate(dd_files, start=1):
        print(f"[INFO] ({idx}/{total}) processing: {dd_path}")
        try:
            row = process_one(
                dd_path=dd_path,
                dataset_root=args.dataset_root,
                output_root=args.output_root,
                rebuilder=args.rebuilder,
                python_exec=args.python_exec,
                frame_threshold=args.frame_threshold,
                disable_feedback=args.disable_feedback,
            )
        except subprocess.TimeoutExpired:
            row = ExperimentRow(
                sample_id=infer_sample_id(dd_path, args.dataset_root),
                level=infer_mode_letter(dd_path),
                codec="",
                original_size="",
                fragment_count="",
                noise_ratio="",
                L1_pass="N",
                L2_pass="N",
                L3_pass="N",
                decoded_expected_frames="-",
                recovery_time="-",
                rebuilt_file="",
                notes="timeout",
            )
        except Exception as e:
            row = ExperimentRow(
                sample_id=infer_sample_id(dd_path, args.dataset_root),
                level=infer_mode_letter(dd_path),
                codec="",
                original_size="",
                fragment_count="",
                noise_ratio="",
                L1_pass="N",
                L2_pass="N",
                L3_pass="N",
                decoded_expected_frames="-",
                recovery_time="-",
                rebuilt_file="",
                notes=f"unexpected error: {e}",
            )
        rows.append(row)

    write_csv(rows, args.csv_path)
    print(f"[INFO] CSV written to: {args.csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
