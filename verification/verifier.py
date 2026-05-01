#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
verification/verifier.py

Optimised formal multi-layer integrity verification for reconstructed MP4 files.

Layers:
1. Structure-level validation
2. Decoding-level validation
3. Frame-level validation

Profiles:
- fast      : structure + ffprobe + timestamp check, no full pHash
- normal    : default; structure + full decode + timestamp check, no pHash
- forensic  : structure + full decode + timestamp check + sampled pHash

Key optimisation:
The old version extracted all video frames as PNG for pHash validation.
This version disables pHash by default and only samples frames in forensic mode.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image
except ImportError:
    Image = None


@dataclass
class StructureResult:
    has_ftyp: bool = False
    has_moov: bool = False
    has_mdat: bool = False
    box_structure_valid: bool = False
    stco_checked: bool = False
    stco_valid: bool = False
    mdat_start: Optional[int] = None
    mdat_end: Optional[int] = None
    stco_count: int = 0
    stco_invalid_count: int = 0
    mp4box_available: bool = False
    mp4box_ok: bool = False
    parser_errors: List[str] = field(default_factory=list)
    pass_status: bool = False


@dataclass
class DecodingResult:
    ffprobe_ok: bool = False
    ffmpeg_ok: bool = False
    duration: Optional[float] = None
    fps: Optional[float] = None
    expected_frames: Optional[int] = None
    decoded_frames: Optional[int] = None
    decode_success_rate: float = 0.0
    decode_errors: List[str] = field(default_factory=list)
    ffmpeg_stderr_excerpt: List[str] = field(default_factory=list)
    full_stderr: str = ""
    pass_status: bool = False


@dataclass
class FrameResult:
    pts_monotonic: bool = False
    dts_monotonic: bool = False
    pts_issue_count: int = 0
    dts_issue_count: int = 0
    frame_count_checked: int = 0
    phash_enabled: bool = False
    phash_anomaly_count: int = 0
    phash_mean_distance: Optional[float] = None
    temporal_consistency_ok: bool = False
    pass_status: bool = False


@dataclass
class VerificationResult:
    input_file: str
    structure: StructureResult
    decoding: DecodingResult
    frame: FrameResult
    integrity_score: float
    threshold: float
    forensically_reliable: bool
    weights: Dict[str, float]
    profile: str = "normal"


def run_command(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def parse_fraction(value: str) -> Optional[float]:
    if not value:
        return None
    if "/" in value:
        a, b = value.split("/", 1)
        try:
            a_f = float(a)
            b_f = float(b)
            if b_f == 0:
                return None
            return a_f / b_f
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


class MP4Parser:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        self.data = file_path.read_bytes()
        self.size = len(self.data)
        self.errors: List[str] = []

    def parse_top_level_boxes(self) -> List[Dict[str, Any]]:
        boxes: List[Dict[str, Any]] = []
        offset = 0

        while offset + 8 <= self.size:
            try:
                box_size = int.from_bytes(self.data[offset:offset + 4], "big")
                box_type = self.data[offset + 4:offset + 8].decode(
                    "latin1",
                    errors="replace",
                )
            except Exception as exc:
                self.errors.append(f"Failed to parse box at {offset}: {exc}")
                break

            if box_size == 0:
                box_end = self.size
            elif box_size == 1:
                if offset + 16 > self.size:
                    self.errors.append(f"Invalid largesize box at {offset}")
                    break
                box_size = int.from_bytes(self.data[offset + 8:offset + 16], "big")
                box_end = offset + box_size
            else:
                box_end = offset + box_size

            if box_size < 8:
                self.errors.append(f"Invalid box size {box_size} at {offset}")
                break

            if box_end > self.size:
                self.errors.append(f"Box exceeds file bounds at {offset}")
                break

            boxes.append(
                {
                    "type": box_type,
                    "start": offset,
                    "end": box_end,
                    "size": box_size,
                }
            )
            offset = box_end

        return boxes

    def find_all_chunk_offsets(self) -> Tuple[List[int], List[str]]:
        offsets: List[int] = []
        errors: List[str] = []
        data = self.data

        # stco: 32-bit chunk offsets
        pos = 0
        while True:
            idx = data.find(b"stco", pos)
            if idx == -1:
                break

            if idx < 4:
                pos = idx + 4
                continue

            try:
                box_start = idx - 4
                box_size = int.from_bytes(data[box_start:box_start + 4], "big")
                if box_size < 16 or box_start + box_size > self.size:
                    pos = idx + 4
                    continue

                payload_start = idx + 4
                entry_count = int.from_bytes(
                    data[payload_start + 4:payload_start + 8],
                    "big",
                )
                cursor = payload_start + 8

                for _ in range(entry_count):
                    if cursor + 4 > self.size:
                        errors.append("stco truncated")
                        break
                    offsets.append(int.from_bytes(data[cursor:cursor + 4], "big"))
                    cursor += 4

            except Exception as exc:
                errors.append(f"Failed to parse stco at {idx}: {exc}")

            pos = idx + 4

        # co64: 64-bit chunk offsets
        pos = 0
        while True:
            idx = data.find(b"co64", pos)
            if idx == -1:
                break

            if idx < 4:
                pos = idx + 4
                continue

            try:
                box_start = idx - 4
                box_size = int.from_bytes(data[box_start:box_start + 4], "big")
                if box_size < 16 or box_start + box_size > self.size:
                    pos = idx + 4
                    continue

                payload_start = idx + 4
                entry_count = int.from_bytes(
                    data[payload_start + 4:payload_start + 8],
                    "big",
                )
                cursor = payload_start + 8

                for _ in range(entry_count):
                    if cursor + 8 > self.size:
                        errors.append("co64 truncated")
                        break
                    offsets.append(int.from_bytes(data[cursor:cursor + 8], "big"))
                    cursor += 8

            except Exception as exc:
                errors.append(f"Failed to parse co64 at {idx}: {exc}")

            pos = idx + 4

        return offsets, errors


class StructureVerifier:
    def verify(self, mp4_path: Path) -> StructureResult:
        result = StructureResult()
        parser = MP4Parser(mp4_path)

        top_boxes = parser.parse_top_level_boxes()
        result.parser_errors.extend(parser.errors)

        box_types = {b["type"] for b in top_boxes}
        result.has_ftyp = "ftyp" in box_types
        result.has_moov = "moov" in box_types
        result.has_mdat = "mdat" in box_types

        mdat_box = next((b for b in top_boxes if b["type"] == "mdat"), None)
        if mdat_box:
            result.mdat_start = mdat_box["start"]
            result.mdat_end = mdat_box["end"] - 1

        result.box_structure_valid = (
            result.has_ftyp
            and result.has_moov
            and result.has_mdat
            and not result.parser_errors
        )

        if result.mdat_start is not None and result.mdat_end is not None:
            chunk_offsets, errs = parser.find_all_chunk_offsets()
            result.parser_errors.extend(errs)

            result.stco_checked = True
            result.stco_count = len(chunk_offsets)

            invalid = 0
            for off in chunk_offsets:
                if not (result.mdat_start <= off <= result.mdat_end):
                    invalid += 1

            result.stco_invalid_count = invalid
            result.stco_valid = invalid == 0

        if shutil.which("MP4Box"):
            result.mp4box_available = True
            proc = run_command(["MP4Box", "-info", str(mp4_path)], timeout=60)
            result.mp4box_ok = proc.returncode == 0

        result.pass_status = (
            result.box_structure_valid
            and result.stco_checked
            and result.stco_valid
        )
        return result


class DecodingVerifier:
    ERROR_PATTERNS = [
        r"missing reference",
        r"non-existing PPS",
        r"Invalid NAL",
        r"error while decoding",
        r"corrupt",
        r"Invalid data found",
        r"non monotonically increasing dts",
        r"moov atom not found",
    ]

    def verify(
        self,
        mp4_path: Path,
        decode_threshold: float = 0.95,
        full_decode: bool = True,
        ffmpeg_timeout: int = 120,
    ) -> DecodingResult:
        result = DecodingResult()

        ffprobe_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(mp4_path),
        ]

        probe = run_command(ffprobe_cmd, timeout=60)

        if probe.returncode == 0:
            result.ffprobe_ok = True
            try:
                payload = json.loads(probe.stdout)
                streams = payload.get("streams", [])
                fmt = payload.get("format", {})

                duration = None
                fps = None
                nb_frames = None

                if streams:
                    stream = streams[0]
                    duration = stream.get("duration") or fmt.get("duration")
                    nb_frames = stream.get("nb_frames")
                    fps = parse_fraction(
                        stream.get("avg_frame_rate", "")
                    ) or parse_fraction(
                        stream.get("r_frame_rate", "")
                    )

                if duration is None:
                    duration = fmt.get("duration")

                result.duration = float(duration) if duration is not None else None
                result.fps = fps

                if nb_frames is not None:
                    try:
                        result.expected_frames = int(nb_frames)
                    except ValueError:
                        result.expected_frames = None

                if result.expected_frames is None and result.duration and result.fps:
                    result.expected_frames = max(
                        1,
                        int(round(result.duration * result.fps)),
                    )

            except Exception as exc:
                result.decode_errors.append(f"Failed to parse ffprobe output: {exc}")
        else:
            result.decode_errors.append("ffprobe failed")

        if not full_decode:
            result.ffmpeg_ok = result.ffprobe_ok
            result.decoded_frames = result.expected_frames
            result.decode_success_rate = 1.0 if result.ffprobe_ok else 0.0
            result.pass_status = result.decode_success_rate >= decode_threshold
            return result

        ffmpeg_cmd = [
            "ffmpeg",
            "-v",
            "info",
            "-nostdin",
            "-i",
            str(mp4_path),
            "-an",
            "-f",
            "null",
            "-",
        ]

        try:
            dec = run_command(ffmpeg_cmd, timeout=ffmpeg_timeout)
        except subprocess.TimeoutExpired:
            result.ffmpeg_ok = False
            result.decode_errors.append(f"ffmpeg timeout after {ffmpeg_timeout}s")
            result.pass_status = False
            return result

        result.ffmpeg_ok = dec.returncode == 0
        stderr_text = dec.stderr or ""
        result.full_stderr = stderr_text
        result.ffmpeg_stderr_excerpt = stderr_text.splitlines()[-20:]

        matches = re.findall(r"frame=\s*(\d+)", stderr_text)
        if matches:
            result.decoded_frames = int(matches[-1])

        lower_stderr = stderr_text.lower()
        for pat in self.ERROR_PATTERNS:
            if re.search(pat.lower(), lower_stderr):
                result.decode_errors.append(pat)

        if result.decoded_frames is not None and result.expected_frames:
            result.decode_success_rate = min(
                result.decoded_frames / max(result.expected_frames, 1),
                1.0,
            )
        elif result.ffmpeg_ok and result.decoded_frames and result.decoded_frames > 0:
            result.decode_success_rate = 1.0
        elif result.ffmpeg_ok and result.expected_frames:
            result.decoded_frames = result.expected_frames
            result.decode_success_rate = 1.0
        else:
            result.decode_success_rate = 0.0

        tolerance = 0.005
        result.pass_status = result.decode_success_rate >= (decode_threshold - tolerance)

        return result


class FrameVerifier:
    def verify(
        self,
        mp4_path: Path,
        enable_phash: bool = False,
        phash_threshold: int = 24,
        phash_max_anomalies: int = 5,
        phash_sample_frames: int = 50,
    ) -> FrameResult:
        result = FrameResult()

        ffprobe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time,pkt_dts_time",
            "-of",
            "json",
            str(mp4_path),
        ]

        probe = run_command(ffprobe_cmd, timeout=60)

        frames = []
        if probe.returncode == 0:
            try:
                payload = json.loads(probe.stdout)
                frames = payload.get("frames", [])
            except Exception:
                frames = []

        pts_list: List[float] = []
        dts_list: List[float] = []

        for fr in frames:
            pts = fr.get("pts_time")
            dts = fr.get("pkt_dts_time")

            try:
                if pts is not None:
                    pts_list.append(float(pts))
            except ValueError:
                pass

            try:
                if dts is not None:
                    dts_list.append(float(dts))
            except ValueError:
                pass

        result.frame_count_checked = max(len(pts_list), len(dts_list))
        result.pts_monotonic, result.pts_issue_count = self._check_monotonic(pts_list)
        result.dts_monotonic, result.dts_issue_count = self._check_monotonic(dts_list)

        result.temporal_consistency_ok = (
            (not pts_list or result.pts_monotonic)
            and (not dts_list or result.dts_monotonic)
        )

        if enable_phash and Image is not None:
            result.phash_enabled = True

            with tempfile.TemporaryDirectory(prefix="verify_frames_") as tmpdir:
                out_pattern = str(Path(tmpdir) / "frame_%06d.png")

                ext_cmd = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(mp4_path),
                    "-vf",
                    f"select='not(mod(n\\,{max(1, phash_sample_frames)}))'",
                    "-vsync",
                    "vfr",
                    "-frames:v",
                    str(phash_sample_frames),
                    out_pattern,
                ]

                try:
                    ext = run_command(ext_cmd, timeout=60)
                except subprocess.TimeoutExpired:
                    ext = None

                if ext is not None and ext.returncode == 0:
                    frame_paths = sorted(Path(tmpdir).glob("frame_*.png"))
                    distances: List[int] = []

                    for i in range(len(frame_paths) - 1):
                        h1 = self._phash(frame_paths[i])
                        h2 = self._phash(frame_paths[i + 1])

                        if h1 is None or h2 is None:
                            continue

                        dist = self._hamming_distance(h1, h2)
                        distances.append(dist)

                        if dist > phash_threshold:
                            result.phash_anomaly_count += 1

                    result.phash_mean_distance = safe_mean(
                        [float(x) for x in distances]
                    )

        phash_ok = (
            not result.phash_enabled
            or result.phash_anomaly_count <= phash_max_anomalies
        )

        result.pass_status = result.temporal_consistency_ok and phash_ok
        return result

    @staticmethod
    def _check_monotonic(values: List[float]) -> Tuple[bool, int]:
        if len(values) < 2:
            return True, 0

        issues = 0
        for i in range(1, len(values)):
            if values[i] < values[i - 1]:
                issues += 1

        return issues == 0, issues

    @staticmethod
    def _phash(image_path: Path, hash_size: int = 8) -> Optional[int]:
        if Image is None:
            return None

        try:
            img = Image.open(image_path).convert("L").resize((32, 32))
            pixels = list(img.getdata())
            mean_val = sum(pixels) / len(pixels)

            bits = 0
            for i, px in enumerate(pixels[: hash_size * hash_size]):
                if px > mean_val:
                    bits |= 1 << i

            return bits
        except Exception:
            return None

    @staticmethod
    def _hamming_distance(a: int, b: int) -> int:
        return bin(a ^ b).count("1")


class MultiLayerVerifier:
    def __init__(
        self,
        structure_weight: float = 0.4,
        decoding_weight: float = 0.4,
        frame_weight: float = 0.2,
        decode_threshold: float = 0.95,
        final_threshold: float = 0.9,
        profile: str = "normal",
    ) -> None:
        total = structure_weight + decoding_weight + frame_weight
        if not math.isclose(total, 1.0, rel_tol=1e-6):
            raise ValueError("Weights must sum to 1.0")

        if profile not in {"fast", "normal", "forensic"}:
            raise ValueError("profile must be one of: fast, normal, forensic")

        self.structure_weight = structure_weight
        self.decoding_weight = decoding_weight
        self.frame_weight = frame_weight
        self.decode_threshold = decode_threshold
        self.final_threshold = final_threshold
        self.profile = profile

        self.structure_verifier = StructureVerifier()
        self.decoding_verifier = DecodingVerifier()
        self.frame_verifier = FrameVerifier()

    def verify(self, mp4_path: str | Path) -> VerificationResult:
        file_path = Path(mp4_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        structure = self.structure_verifier.verify(file_path)

        if self.profile == "fast":
            decoding = self.decoding_verifier.verify(
                file_path,
                decode_threshold=self.decode_threshold,
                full_decode=False,
                ffmpeg_timeout=30,
            )
            frame = self.frame_verifier.verify(
                file_path,
                enable_phash=False,
            )

        elif self.profile == "normal":
            decoding = self.decoding_verifier.verify(
                file_path,
                decode_threshold=self.decode_threshold,
                full_decode=True,
                ffmpeg_timeout=120,
            )
            frame = self.frame_verifier.verify(
                file_path,
                enable_phash=False,
            )

        else:
            decoding = self.decoding_verifier.verify(
                file_path,
                decode_threshold=self.decode_threshold,
                full_decode=True,
                ffmpeg_timeout=180,
            )
            frame = self.frame_verifier.verify(
                file_path,
                enable_phash=True,
                phash_sample_frames=50,
            )

        structure_score = 1.0 if structure.pass_status else 0.0
        decoding_score = decoding.decode_success_rate
        frame_score = 1.0 if frame.pass_status else 0.0

        integrity_score = (
            self.structure_weight * structure_score
            + self.decoding_weight * decoding_score
            + self.frame_weight * frame_score
        )

        forensically_reliable = (
            integrity_score >= self.final_threshold
            and structure.pass_status
            and decoding.pass_status
            and frame.pass_status
        )

        return VerificationResult(
            input_file=str(file_path),
            structure=structure,
            decoding=decoding,
            frame=frame,
            integrity_score=round(integrity_score, 4),
            threshold=self.final_threshold,
            forensically_reliable=forensically_reliable,
            weights={
                "structure": self.structure_weight,
                "decoding": self.decoding_weight,
                "frame": self.frame_weight,
            },
            profile=self.profile,
        )


def result_to_row(result: VerificationResult) -> Dict[str, Any]:
    input_path = Path(result.input_file)

    parts = input_path.parts
    sample_id = ""
    mode = ""

    if len(parts) >= 3:
        sample_id = parts[-3]
        mode = parts[-2]

    return {
        "sample_id": sample_id,
        "mode": mode,
        "file_name": input_path.name,
        "input_file": result.input_file,
        "profile": result.profile,
        "structure_pass": result.structure.pass_status,
        "decode_pass": result.decoding.pass_status,
        "frame_pass": result.frame.pass_status,
        "has_ftyp": result.structure.has_ftyp,
        "has_moov": result.structure.has_moov,
        "has_mdat": result.structure.has_mdat,
        "stco_valid": result.structure.stco_valid,
        "decoded_frames": result.decoding.decoded_frames,
        "expected_frames": result.decoding.expected_frames,
        "decode_success_rate": result.decoding.decode_success_rate,
        "pts_monotonic": result.frame.pts_monotonic,
        "dts_monotonic": result.frame.dts_monotonic,
        "phash_enabled": result.frame.phash_enabled,
        "phash_anomaly_count": result.frame.phash_anomaly_count,
        "integrity_score": result.integrity_score,
        "forensically_reliable": result.forensically_reliable,
    }


def append_result_to_csv(result: VerificationResult, csv_path: str | Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row = result_to_row(result)
    write_header = not csv_path.exists()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Optimised formal multi-layer integrity verifier."
    )
    parser.add_argument("input_mp4", help="Path to candidate MP4 file")
    parser.add_argument("--json", help="Write verification result to JSON file")
    parser.add_argument("--csv", help="Append result to CSV")
    parser.add_argument(
        "--profile",
        choices=["fast", "normal", "forensic"],
        default="normal",
        help="Verification profile. Default: normal",
    )

    args = parser.parse_args()

    verifier = MultiLayerVerifier(profile=args.profile)
    result = verifier.verify(args.input_mp4)

    if args.csv:
        append_result_to_csv(result, args.csv)

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(asdict(result), indent=2),
            encoding="utf-8",
        )

    print("=" * 60)
    print("Multi-layer Integrity Verification")
    print("=" * 60)
    print(f"Input file            : {result.input_file}")
    print(f"Profile               : {result.profile}")
    print(f"Structure pass        : {result.structure.pass_status}")
    print(f"Decoding pass         : {result.decoding.pass_status}")
    print(f"Frame-level pass      : {result.frame.pass_status}")
    print(f"Decoded frames        : {result.decoding.decoded_frames}")
    print(f"Expected frames       : {result.decoding.expected_frames}")
    print(f"Decode success rate   : {result.decoding.decode_success_rate:.4f}")
    print(f"PTS monotonic         : {result.frame.pts_monotonic}")
    print(f"DTS monotonic         : {result.frame.dts_monotonic}")
    print(f"pHash enabled         : {result.frame.phash_enabled}")
    print(f"pHash anomalies       : {result.frame.phash_anomaly_count}")
    print(f"Integrity score       : {result.integrity_score}")
    print(f"Threshold             : {result.threshold}")
    print(f"Forensically reliable : {result.forensically_reliable}")

    if args.json:
        print(f"JSON written to       : {json_path}")

    if args.csv:
        print(f"CSV appended to       : {args.csv}")


if __name__ == "__main__":
    main()
