#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
evaluator.py

Evaluation module for fragmented MP4 reconstruction experiments.

Implements:
1. Fragment-level classification metrics
   - TP, FP, FN, TN
   - Precision
   - Recall
   - Specificity
   - F1 Score

2. Reconstruction quality metrics
   - Fragment sequence accuracy
   - Structural reconstruction fidelity
   - Playback integrity
   - Integrity score
   - False positive rate (study-specific predicted-fragment error ratio)

Expected dataset layout:
dataset/
    video_sample_xx/
        original.mp4
        metadata.json
        meta/
            boxes.txt
            summary.txt
            ffprobe.json
        mode_A/
            mapping.json
            ...
        mode_B/
            mapping.json
            ...
        ...

Typical usage:
python evaluation/evaluator.py \
    --sample-dir dataset/video_sample_09 \
    --mode mode_B \
    --rebuilt output/video_sample_09/mode_B/rebuilt_lake_1080p_back_frag_medium.mp4 \
    --selected-fragments "7169-2368070,2368070-4604525,4604525-6831388,6831388-9021150,9021150-11212181"

Or evaluate from a recovery result JSON:
python evaluation/evaluator.py \
    --sample-dir dataset/video_sample_09 \
    --mode mode_B \
    --rebuilt output/video_sample_09/mode_B/rebuilt_lake_1080p_back_frag_medium.mp4 \
    --result-json output/video_sample_09/mode_B/recovery_result.json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ----------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------

@dataclass
class FragmentRecord:
    fragment_id: str
    source_start: Optional[int]
    source_end: Optional[int]
    original_order: Optional[int]
    shuffled_order: Optional[int]
    is_noise: bool
    is_metadata: bool = False
    size: Optional[int] = None


@dataclass
class EvalResult:
    sample_id: str
    mode: str
    rebuilt_path: str

    fragment_count_gt: int
    fragment_count_pred: int
    matched_gt_fragments: int

    # --- New classification metrics ---
    TP: int
    FP: int
    FN: int
    TN: int
    precision: float
    recall: float
    specificity: float
    f1_score: float

    # --- Original reconstruction metrics ---
    fragment_sequence_accuracy: float
    structural_reconstruction_fidelity: float
    playback_integrity: float
    false_positive_rate: float
    integrity_score: float

    top_level_box_similarity: float
    path_similarity: float
    original_duration: Optional[float]
    rebuilt_duration: Optional[float]
    expected_frames: Optional[int]
    decoded_frames: Optional[int]

    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "mode": self.mode,
            "rebuilt_path": self.rebuilt_path,

            "fragment_count_gt": self.fragment_count_gt,
            "fragment_count_pred": self.fragment_count_pred,
            "matched_gt_fragments": self.matched_gt_fragments,

            "TP": self.TP,
            "FP": self.FP,
            "FN": self.FN,
            "TN": self.TN,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "specificity": round(self.specificity, 6),
            "f1_score": round(self.f1_score, 6),

            "fragment_sequence_accuracy": round(self.fragment_sequence_accuracy, 6),
            "structural_reconstruction_fidelity": round(self.structural_reconstruction_fidelity, 6),
            "playback_integrity": round(self.playback_integrity, 6),
            "false_positive_rate": round(self.false_positive_rate, 6),
            "integrity_score": round(self.integrity_score, 6),

            "top_level_box_similarity": round(self.top_level_box_similarity, 6),
            "path_similarity": round(self.path_similarity, 6),
            "original_duration": self.original_duration,
            "rebuilt_duration": self.rebuilt_duration,
            "expected_frames": self.expected_frames,
            "decoded_frames": self.decoded_frames,
            "notes": self.notes,
        }


# ----------------------------------------------------------------------
# JSON / text helpers
# ----------------------------------------------------------------------

def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


# ----------------------------------------------------------------------
# Mapping / ground truth loading
# ----------------------------------------------------------------------

def load_mapping(mapping_path: Path) -> List[FragmentRecord]:
    mapping = load_json(mapping_path)
    records: List[FragmentRecord] = []

    for item in mapping.get("fragments", []):
        records.append(
            FragmentRecord(
                fragment_id=str(item.get("fragment_id")),
                source_start=safe_int(item.get("source_start")),
                source_end=safe_int(item.get("source_end")),
                original_order=safe_int(item.get("original_order")),
                shuffled_order=safe_int(item.get("shuffled_order")),
                is_noise=bool(item.get("is_noise", False)),
                is_metadata=bool(item.get("is_metadata", False)),
                size=safe_int(item.get("size")),
            )
        )
    return records


def get_target_fragments(records: Sequence[FragmentRecord]) -> List[FragmentRecord]:
    """
    Return real target fragments only, excluding noise.
    Sort by original_order as the ground truth sequence.
    """
    out = [
        r for r in records
        if (not r.is_noise)
        and r.source_start is not None
        and r.source_end is not None
        and r.original_order is not None
    ]
    out.sort(key=lambda r: r.original_order)
    return out


def get_noise_fragments(records: Sequence[FragmentRecord]) -> List[FragmentRecord]:
    """
    Return noise fragments only.
    """
    out = [
        r for r in records
        if r.is_noise
    ]
    return out


# ----------------------------------------------------------------------
# Predicted selected fragments loading
# ----------------------------------------------------------------------

def parse_selected_fragments_arg(text: str) -> List[Tuple[int, int]]:
    """
    Parse "start-end,start-end,..."
    Example: "7169-2368070,2368070-4604525"
    """
    if not text.strip():
        return []

    intervals: List[Tuple[int, int]] = []
    parts = [p.strip() for p in text.split(",") if p.strip()]

    for part in parts:
        if "-" not in part:
            raise ValueError(f"Invalid fragment interval: {part}")
        a, b = part.split("-", 1)
        start = int(a.strip())
        end = int(b.strip())
        intervals.append((start, end))

    return intervals


def load_selected_fragments_from_result_json(path: Path) -> List[Tuple[int, int]]:
    """
    Try to extract selected fragments from recovery result JSON.
    Supports a few likely key layouts.
    """
    obj = load_json(path)

    candidates = [
        obj.get("selected_fragments"),
        obj.get("scan_result", {}).get("selected_fragments"),
        obj.get("scan_result", {}).get("fragments"),
    ]

    for c in candidates:
        if isinstance(c, list) and c:
            parsed: List[Tuple[int, int]] = []
            for item in c:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    parsed.append((int(item[0]), int(item[1])))
                elif isinstance(item, dict):
                    start = item.get("start") or item.get("start_offset")
                    end = item.get("end") or item.get("end_offset")
                    if start is not None and end is not None:
                        parsed.append((int(start), int(end)))
            if parsed:
                return parsed

    return []


# ----------------------------------------------------------------------
# Fragment overlap / sequence metrics
# ----------------------------------------------------------------------

def interval_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """
    Inclusive start, exclusive end interpretation for predicted intervals.
    """
    start = max(a[0], b[0])
    end = min(a[1], b[1])
    return max(0, end - start)


def gt_fragment_interval(gt: FragmentRecord) -> Tuple[int, int]:
    """
    Convert mapping record to Python-style [start, end) interval.
    source_end in dataset is inclusive, so +1 here.
    """
    assert gt.source_start is not None
    assert gt.source_end is not None
    return (gt.source_start, gt.source_end + 1)


def noise_fragment_interval_from_pool(record: FragmentRecord, mapping_obj: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """
    Noise fragments in your mapping usually do not have source_start/source_end,
    but they do occupy [pool_start, pool_end) positions inside the synthetic .dd pool.
    """
    for item in mapping_obj.get("fragments", []):
        if str(item.get("fragment_id")) == record.fragment_id:
            pool_start = safe_int(item.get("pool_start"))
            pool_end = safe_int(item.get("pool_end"))
            if pool_start is not None and pool_end is not None:
                return (pool_start, pool_end)
    return None


def match_predicted_to_gt(
    predicted: Sequence[Tuple[int, int]],
    gt_fragments: Sequence[FragmentRecord],
    overlap_ratio_threshold: float = 0.10,
) -> List[Optional[FragmentRecord]]:
    """
    For each predicted interval, match it to the GT fragment with the largest overlap.

    A match is accepted only when:
    overlap / gt_length >= overlap_ratio_threshold
    """
    matches: List[Optional[FragmentRecord]] = []

    for pred in predicted:
        best_gt: Optional[FragmentRecord] = None
        best_overlap = 0

        for gt in gt_fragments:
            gt_iv = gt_fragment_interval(gt)
            ov = interval_overlap(pred, gt_iv)
            if ov > best_overlap:
                best_overlap = ov
                best_gt = gt

        if best_gt is None:
            matches.append(None)
            continue

        gt_len = (best_gt.source_end - best_gt.source_start + 1) if (
            best_gt.source_start is not None and best_gt.source_end is not None
        ) else 0

        ratio = (best_overlap / gt_len) if gt_len > 0 else 0.0
        if ratio >= overlap_ratio_threshold:
            matches.append(best_gt)
        else:
            matches.append(None)

    return matches


def match_predicted_to_records(
    predicted: Sequence[Tuple[int, int]],
    records: Sequence[FragmentRecord],
    overlap_ratio_threshold: float = 0.10,
    mapping_obj: Optional[Dict[str, Any]] = None,
    use_pool_for_noise: bool = False,
) -> List[Optional[FragmentRecord]]:
    """
    Generic matcher for predicted intervals against arbitrary fragment records.

    If use_pool_for_noise=True, intervals for noise fragments are derived from
    pool_start/pool_end in mapping JSON because source_start/source_end are null.
    """
    matches: List[Optional[FragmentRecord]] = []

    for pred in predicted:
        best_record: Optional[FragmentRecord] = None
        best_overlap = 0
        best_len = 0

        for rec in records:
            if use_pool_for_noise:
                if mapping_obj is None:
                    continue
                rec_iv = noise_fragment_interval_from_pool(rec, mapping_obj)
                if rec_iv is None:
                    continue
                rec_len = rec_iv[1] - rec_iv[0]
            else:
                if rec.source_start is None or rec.source_end is None:
                    continue
                rec_iv = gt_fragment_interval(rec)
                rec_len = rec.source_end - rec.source_start + 1

            ov = interval_overlap(pred, rec_iv)
            if ov > best_overlap:
                best_overlap = ov
                best_record = rec
                best_len = rec_len

        if best_record is None:
            matches.append(None)
            continue

        ratio = (best_overlap / best_len) if best_len > 0 else 0.0
        if ratio >= overlap_ratio_threshold:
            matches.append(best_record)
        else:
            matches.append(None)

    return matches


def compute_classification_metrics(
    predicted: Sequence[Tuple[int, int]],
    gt_fragments: Sequence[FragmentRecord],
    noise_fragments: Sequence[FragmentRecord],
    mapping_obj: Dict[str, Any],
    overlap_ratio_threshold: float = 0.10,
) -> Dict[str, Any]:
    """
    Compute fragment-level classification metrics.

    Definitions used in this study:
    - TP: unique target fragments correctly identified
    - FP: non-target fragments incorrectly selected
          (unique matched noise fragments + unmatched non-target predictions)
    - FN: target fragments missed
    - TN: noise fragments not selected

    Notes:
    - GT target fragments are matched using source intervals.
    - Noise fragments are matched using pool intervals.
    - A predicted interval that matches neither GT nor noise is still counted as FP.
    """
    gt_matches = match_predicted_to_records(
        predicted=predicted,
        records=gt_fragments,
        overlap_ratio_threshold=overlap_ratio_threshold,
        mapping_obj=mapping_obj,
        use_pool_for_noise=False,
    )

    noise_matches = match_predicted_to_records(
        predicted=predicted,
        records=noise_fragments,
        overlap_ratio_threshold=overlap_ratio_threshold,
        mapping_obj=mapping_obj,
        use_pool_for_noise=True,
    )

    tp_set = set()
    matched_noise_set = set()
    unknown_fp_count = 0

    for gt_m, noise_m in zip(gt_matches, noise_matches):
        if gt_m is not None:
            tp_set.add(gt_m.fragment_id)
        else:
            if noise_m is not None:
                matched_noise_set.add(noise_m.fragment_id)
            else:
                unknown_fp_count += 1

    TP = len(tp_set)
    FN = max(0, len(gt_fragments) - TP)
    FP = len(matched_noise_set) + unknown_fp_count
    TN = max(0, len(noise_fragments) - len(matched_noise_set))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1_score,
    }


def fragment_sequence_accuracy(
    predicted: Sequence[Tuple[int, int]],
    gt_fragments: Sequence[FragmentRecord],
) -> Tuple[float, int]:
    """
    Paper-aligned version:
    proportion of correctly ordered adjacent GT relationships.

    Ground-truth denominator = total adjacent pairs defined in GT = N - 1.
    Numerator = number of GT adjacent pairs preserved in the predicted order.
    """
    n = len(gt_fragments)
    if n <= 1:
        return 1.0, n

    matches = match_predicted_to_gt(predicted, gt_fragments)
    pred_orders: List[int] = []

    for m in matches:
        if m is not None and m.original_order is not None:
            pred_orders.append(m.original_order)

    # Deduplicate while preserving order
    seen = set()
    ordered_unique: List[int] = []
    for x in pred_orders:
        if x not in seen:
            ordered_unique.append(x)
            seen.add(x)

    correct_adjacent = 0
    for i in range(len(ordered_unique) - 1):
        if ordered_unique[i + 1] == ordered_unique[i] + 1:
            correct_adjacent += 1

    total_gt_adjacent = max(1, n - 1)
    return correct_adjacent / total_gt_adjacent, len(ordered_unique)


def false_positive_rate(
    predicted: Sequence[Tuple[int, int]],
    gt_fragments: Sequence[FragmentRecord],
) -> float:
    """
    Study-specific FPR:
    N_incorrect / N_total_predicted

    A predicted interval is incorrect if it does not overlap any real GT fragment.
    """
    if not predicted:
        return 0.0

    incorrect = 0
    for pred in predicted:
        has_overlap = False
        for gt in gt_fragments:
            if interval_overlap(pred, gt_fragment_interval(gt)) > 0:
                has_overlap = True
                break
        if not has_overlap:
            incorrect += 1

    return incorrect / len(predicted)


# ----------------------------------------------------------------------
# MP4 structure parsing
# ----------------------------------------------------------------------

_CONTAINER_BOX_TYPES = {
    "moov", "trak", "mdia", "minf", "stbl", "edts", "dinf", "mvex", "moof",
    "traf", "mfra", "udta", "meta", "ilst", "ipro", "sinf", "schi"
}


def read_u32_be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "big", signed=False)


def read_box_header(data: bytes, offset: int) -> Optional[Tuple[int, str, int]]:
    """
    Return (box_size, box_type, header_size)
    Supports standard 32-bit and extended 64-bit size.
    """
    if offset + 8 > len(data):
        return None

    size32 = read_u32_be(data, offset)
    box_type = data[offset + 4:offset + 8].decode("ascii", errors="ignore")
    header_size = 8

    if size32 == 1:
        if offset + 16 > len(data):
            return None
        size64 = int.from_bytes(data[offset + 8:offset + 16], "big", signed=False)
        return size64, box_type, 16

    if size32 == 0:
        return len(data) - offset, box_type, 8

    return size32, box_type, header_size


def parse_mp4_box_paths(
    path: Path,
    max_depth: int = 8,
) -> Tuple[List[str], List[str]]:
    """
    Parse top-level box types and nested path strings.
    Ignores offsets and sizes when generating paths.

    Returns:
        (top_level_box_types, path_list)
    """
    with open(path, "rb") as f:
        data = f.read()

    top_level: List[str] = []
    paths: List[str] = []

    def walk(start: int, end: int, parent_path: str, depth: int) -> None:
        if depth > max_depth:
            return

        cursor = start
        while cursor + 8 <= end and cursor + 8 <= len(data):
            header = read_box_header(data, cursor)
            if header is None:
                break

            box_size, box_type, header_size = header
            if box_size < header_size or cursor + box_size > len(data):
                break

            current_path = f"{parent_path}/{box_type}" if parent_path else box_type
            paths.append(current_path)

            payload_start = cursor + header_size
            payload_end = cursor + box_size

            if depth == 0:
                top_level.append(box_type)

            if box_type in _CONTAINER_BOX_TYPES:
                walk(payload_start, payload_end, current_path, depth + 1)

            cursor += box_size

    walk(0, len(data), "", 0)
    return top_level, paths


def jaccard_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def structural_reconstruction_fidelity(
    original_mp4: Path,
    rebuilt_mp4: Path,
) -> Tuple[float, float, float]:
    """
    Compare structure while ignoring offsets.

    Returns:
        final_score, top_level_similarity, path_similarity
    """
    if not original_mp4.is_file() or not rebuilt_mp4.is_file():
        return 0.0, 0.0, 0.0

    try:
        gt_top, gt_paths = parse_mp4_box_paths(original_mp4)
        rb_top, rb_paths = parse_mp4_box_paths(rebuilt_mp4)
    except Exception:
        return 0.0, 0.0, 0.0

    top_sim = jaccard_similarity(gt_top, rb_top)
    path_sim = jaccard_similarity(gt_paths, rb_paths)

    final_score = 0.3 * top_sim + 0.7 * path_sim
    return final_score, top_sim, path_sim


# ----------------------------------------------------------------------
# Playback integrity
# ----------------------------------------------------------------------

def run_ffprobe_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None

    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            return None
        return json.loads(result.stdout)
    except Exception:
        return None


def ffprobe_count_frames(path: Path) -> Optional[int]:
    """
    Count decoded frames with ffprobe.
    """
    if not path.is_file():
        return None

    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "default=nokey=1:noprint_wrappers=1",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            return None
        txt = result.stdout.strip()
        if not txt or txt == "N/A":
            return None
        return int(txt)
    except Exception:
        return None


def extract_original_duration_and_expected_frames(
    sample_dir: Path,
    original_mp4: Path,
) -> Tuple[Optional[float], Optional[int]]:
    """
    Priority:
    1. metadata.json if enough fields exist
    2. meta/ffprobe.json if present
    3. direct ffprobe on original.mp4
    """
    metadata_path = sample_dir / "metadata.json"
    ffprobe_json_path = sample_dir / "meta" / "ffprobe.json"

    duration: Optional[float] = None
    expected_frames: Optional[int] = None

    if metadata_path.is_file():
        try:
            metadata = load_json(metadata_path)
            duration = safe_float(metadata.get("duration"))
            expected_frames = safe_int(metadata.get("frame_count"))
        except Exception:
            pass

    if (duration is None or expected_frames is None) and ffprobe_json_path.is_file():
        try:
            obj = load_json(ffprobe_json_path)
            duration = duration if duration is not None else safe_float(
                obj.get("format", {}).get("duration")
            )

            if expected_frames is None:
                for s in obj.get("streams", []):
                    if s.get("codec_type") == "video":
                        nb_frames = safe_int(s.get("nb_frames"))
                        if nb_frames is not None:
                            expected_frames = nb_frames
                            break
        except Exception:
            pass

    if duration is None or expected_frames is None:
        obj = run_ffprobe_json(original_mp4)
        if obj:
            duration = duration if duration is not None else safe_float(
                obj.get("format", {}).get("duration")
            )
            if expected_frames is None:
                for s in obj.get("streams", []):
                    if s.get("codec_type") == "video":
                        nb_frames = safe_int(s.get("nb_frames"))
                        if nb_frames is not None:
                            expected_frames = nb_frames
                            break

    if expected_frames is None and duration is not None:
        obj = run_ffprobe_json(original_mp4)
        if obj:
            for s in obj.get("streams", []):
                if s.get("codec_type") == "video":
                    rate = s.get("avg_frame_rate") or s.get("r_frame_rate")
                    fps = parse_ffmpeg_rate(rate)
                    if fps and duration:
                        expected_frames = int(round(fps * duration))
                        break

    return duration, expected_frames


def parse_ffmpeg_rate(rate: Any) -> Optional[float]:
    if not rate or not isinstance(rate, str):
        return None
    if "/" in rate:
        a, b = rate.split("/", 1)
        try:
            a_f = float(a)
            b_f = float(b)
            if b_f == 0:
                return None
            return a_f / b_f
        except Exception:
            return None
    try:
        return float(rate)
    except Exception:
        return None


def playback_integrity(
    rebuilt_mp4: Path,
    original_duration: Optional[float],
    expected_frames: Optional[int],
) -> Tuple[float, Optional[float], Optional[int]]:
    """
    Playback integrity reflects actual decodability.

    Preferred:
    decoded_frames / expected_frames

    Fallback:
    rebuilt_duration / original_duration
    """
    if not rebuilt_mp4.is_file():
        return 0.0, None, None

    rebuilt_probe = run_ffprobe_json(rebuilt_mp4)
    rebuilt_duration = None
    if rebuilt_probe:
        rebuilt_duration = safe_float(rebuilt_probe.get("format", {}).get("duration"))

    decoded_frames = ffprobe_count_frames(rebuilt_mp4)

    if decoded_frames is not None and expected_frames and expected_frames > 0:
        score = min(1.0, max(0.0, decoded_frames / expected_frames))
        return score, rebuilt_duration, decoded_frames

    if rebuilt_duration is not None and original_duration and original_duration > 0:
        score = min(1.0, max(0.0, rebuilt_duration / original_duration))
        return score, rebuilt_duration, decoded_frames

    return 0.0, rebuilt_duration, decoded_frames


# ----------------------------------------------------------------------
# Integrity score
# ----------------------------------------------------------------------

def integrity_score(
    structural_score: float,
    playback_score: float,
    sequence_score: float,
    w_structure: float = 0.4,
    w_playback: float = 0.4,
    w_sequence: float = 0.2,
) -> float:
    """
    Weighted forensic integrity score.
    """
    total = w_structure + w_playback + w_sequence
    if total <= 0:
        return 0.0

    return (
        w_structure * structural_score +
        w_playback * playback_score +
        w_sequence * sequence_score
    ) / total


# ----------------------------------------------------------------------
# Main evaluator
# ----------------------------------------------------------------------

class Evaluator:
    def __init__(self, sample_dir: Path, mode: str):
        self.sample_dir = sample_dir
        self.mode = mode

        self.original_mp4 = sample_dir / "original.mp4"
        self.metadata_json = sample_dir / "metadata.json"
        self.mapping_json = sample_dir / mode / "mapping.json"

        if not self.original_mp4.is_file():
            raise FileNotFoundError(f"Missing original.mp4: {self.original_mp4}")
        if not self.mapping_json.is_file():
            raise FileNotFoundError(f"Missing mapping.json: {self.mapping_json}")

        self.mapping_obj = load_json(self.mapping_json)
        self.mapping_records = load_mapping(self.mapping_json)
        self.gt_fragments = get_target_fragments(self.mapping_records)
        self.noise_fragments = get_noise_fragments(self.mapping_records)

    def evaluate(
        self,
        rebuilt_mp4: Path,
        predicted_fragments: Sequence[Tuple[int, int]],
    ) -> EvalResult:
        sample_id = self.sample_dir.name

        cls_metrics = compute_classification_metrics(
            predicted=predicted_fragments,
            gt_fragments=self.gt_fragments,
            noise_fragments=self.noise_fragments,
            mapping_obj=self.mapping_obj,
        )

        seq_acc, matched_gt = fragment_sequence_accuracy(
            predicted=predicted_fragments,
            gt_fragments=self.gt_fragments,
        )

        fpr = false_positive_rate(
            predicted=predicted_fragments,
            gt_fragments=self.gt_fragments,
        )

        struct_score, top_sim, path_sim = structural_reconstruction_fidelity(
            original_mp4=self.original_mp4,
            rebuilt_mp4=rebuilt_mp4,
        )

        orig_duration, expected_frames = extract_original_duration_and_expected_frames(
            sample_dir=self.sample_dir,
            original_mp4=self.original_mp4,
        )

        play_score, rebuilt_duration, decoded_frames = playback_integrity(
            rebuilt_mp4=rebuilt_mp4,
            original_duration=orig_duration,
            expected_frames=expected_frames,
        )

        integ = integrity_score(
            structural_score=struct_score,
            playback_score=play_score,
            sequence_score=seq_acc,
        )

        notes = ""
        if not rebuilt_mp4.is_file():
            notes = "rebuilt_mp4_missing"
        elif decoded_frames is None:
            notes = "decoded_frames_unavailable"

        return EvalResult(
            sample_id=sample_id,
            mode=self.mode,
            rebuilt_path=str(rebuilt_mp4),

            fragment_count_gt=len(self.gt_fragments),
            fragment_count_pred=len(predicted_fragments),
            matched_gt_fragments=matched_gt,

            TP=cls_metrics["TP"],
            FP=cls_metrics["FP"],
            FN=cls_metrics["FN"],
            TN=cls_metrics["TN"],
            precision=cls_metrics["precision"],
            recall=cls_metrics["recall"],
            specificity=cls_metrics["specificity"],
            f1_score=cls_metrics["f1_score"],

            fragment_sequence_accuracy=seq_acc,
            structural_reconstruction_fidelity=struct_score,
            playback_integrity=play_score,
            false_positive_rate=fpr,
            integrity_score=integ,

            top_level_box_similarity=top_sim,
            path_similarity=path_sim,
            original_duration=orig_duration,
            rebuilt_duration=rebuilt_duration,
            expected_frames=expected_frames,
            decoded_frames=decoded_frames,
            notes=notes,
        )


# ----------------------------------------------------------------------
# CSV helpers
# ----------------------------------------------------------------------

def save_result_csv(result: EvalResult, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = result.to_dict()

    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate fragmented MP4 reconstruction results.")
    parser.add_argument("--sample-dir", required=True, help="Path to dataset/video_sample_xx")
    parser.add_argument("--mode", required=True, help="mode_A / mode_B / mode_C / mode_D / mode_E")
    parser.add_argument("--rebuilt", required=True, help="Path to rebuilt MP4")
    parser.add_argument(
        "--selected-fragments",
        default="",
        help='Predicted intervals, e.g. "7169-2368070,2368070-4604525"',
    )
    parser.add_argument(
        "--result-json",
        default="",
        help="Recovery result JSON file containing selected_fragments",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="Optional CSV output path",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    rebuilt_mp4 = Path(args.rebuilt)

    predicted_fragments: List[Tuple[int, int]] = []

    if args.result_json:
        predicted_fragments = load_selected_fragments_from_result_json(Path(args.result_json))

    if not predicted_fragments and args.selected_fragments:
        predicted_fragments = parse_selected_fragments_arg(args.selected_fragments)

    evaluator = Evaluator(sample_dir=sample_dir, mode=args.mode)
    result = evaluator.evaluate(
        rebuilt_mp4=rebuilt_mp4,
        predicted_fragments=predicted_fragments,
    )

    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))

    if args.csv:
        save_result_csv(result, Path(args.csv))


if __name__ == "__main__":
    main()
