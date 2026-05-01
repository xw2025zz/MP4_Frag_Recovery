#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
verification/debug_validator.py

Debug-oriented validator for recovered MP4 files.

This module keeps the original validation philosophy:
1. Container-level quick checks
2. NAL sequence inspection
3. FFmpeg decodability test

It is intended for recovery debugging rather than final evaluation.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List


class DebugValidator:
    """
    Performs lightweight three-layer debugging validation on a recovered MP4 file.
    """

    def __init__(self, file_path: str, ffmpeg_path: str = "ffmpeg") -> None:
        self.file_path = Path(file_path)
        self.ffmpeg_path = ffmpeg_path

    def full_validation(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}

        container_result = self.check_container()
        result.update(container_result)

        nal_result = self.check_nal_sequence()
        result.update(nal_result)

        decoder_result = self.check_decodability()
        result.update(decoder_result)

        threshold = 80
        result["overall_valid"] = (
            result.get("container_score", 0) >= threshold
            and result.get("nal_score", 0) >= threshold
            and result.get("decodable", False)
        )

        return result

    def check_container(self) -> Dict[str, Any]:
        errors: List[str] = []
        found_boxes = set()

        try:
            data = self.file_path.read_bytes()
        except Exception as exc:
            errors.append(f"Failed to read file: {exc}")
            return {"container_score": 0, "container_errors": errors, "found_boxes": []}

        mandatory_boxes = {b"ftyp", b"moov", b"mdat"}
        offset = 0

        try:
            while offset < len(data) - 8:
                box_size = int.from_bytes(data[offset:offset + 4], "big")
                box_type = data[offset + 4:offset + 8]

                if box_size == 0:
                    break
                if box_size < 8:
                    errors.append(f"Invalid box size {box_size} at offset {offset}")
                    break
                if offset + box_size > len(data):
                    errors.append(f"Box exceeds file bounds at offset {offset}")
                    break

                if box_type in mandatory_boxes:
                    found_boxes.add(box_type)

                offset += box_size
        except Exception as exc:
            errors.append(f"Error parsing boxes: {exc}")

        missing = mandatory_boxes - found_boxes
        if missing:
            errors.append(f"Missing mandatory boxes: {[b.decode() for b in missing]}")

        score = max(0, 100 - len(errors) * 20)
        return {
            "container_score": min(score, 100),
            "container_errors": errors,
            "found_boxes": [b.decode() for b in sorted(found_boxes)],
        }

    def check_nal_sequence(self) -> Dict[str, Any]:
        errors: List[str] = []

        try:
            data = self.file_path.read_bytes()
        except Exception as exc:
            errors.append(f"Failed to read file: {exc}")
            return {"nal_score": 0, "nal_errors": errors, "nal_unit_count": 0}

        nal_units = []
        i = 0
        data_len = len(data)

        while i < data_len - 4:
            if data[i] == 0 and data[i + 1] == 0:
                if data[i + 2] == 1:
                    start_code_len = 3
                    start = i + 3
                elif i + 3 < data_len and data[i + 2] == 0 and data[i + 3] == 1:
                    start_code_len = 4
                    start = i + 4
                else:
                    i += 1
                    continue

                end = start
                while end < data_len - 3:
                    if (
                        data[end] == 0
                        and data[end + 1] == 0
                        and (
                            data[end + 2] == 1
                            or (end + 3 < data_len and data[end + 2] == 0 and data[end + 3] == 1)
                        )
                    ):
                        break
                    end += 1

                nal_data = data[start:end]
                if nal_data:
                    nal_type = nal_data[0] & 0x1F
                    nal_units.append(
                        {
                            "offset": start - start_code_len,
                            "size": len(nal_data) + start_code_len,
                            "type": nal_type,
                            "type_name": self._nal_type_name(nal_type),
                        }
                    )
                i = end
            else:
                i += 1

        if not nal_units:
            errors.append("No NAL units found (possibly not H.264 or file corrupt)")
        else:
            sps_found = False
            pps_found = False
            idr_count = 0

            for unit in nal_units:
                if unit["type"] == 7:
                    sps_found = True
                elif unit["type"] == 8:
                    pps_found = True
                elif unit["type"] == 5:
                    idr_count += 1
                    if not sps_found or not pps_found:
                        errors.append(f"IDR frame at offset {unit['offset']} before SPS/PPS")
                    sps_found = False
                    pps_found = False

            if idr_count == 0:
                errors.append("No IDR (key) frames found")

        score = max(0, 100 - len(errors) * 15)
        return {
            "nal_score": min(score, 100),
            "nal_errors": errors,
            "nal_unit_count": len(nal_units),
        }

    def _nal_type_name(self, nal_type: int) -> str:
        names = {
            1: "non-IDR slice",
            5: "IDR slice",
            6: "SEI",
            7: "SPS",
            8: "PPS",
            9: "AUD",
            10: "end of sequence",
            11: "end of stream",
            12: "filler",
        }
        return names.get(nal_type, f"unknown ({nal_type})")

    def check_decodability(self) -> Dict[str, Any]:
        cmd = [
            self.ffmpeg_path,
            "-v", "error",
            "-i", str(self.file_path),
            "-f", "null",
            "-"
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "decodable": False,
                "decoded_frames": 0,
                "ffmpeg_stderr": "Timeout",
                "ffmpeg_returncode": -1,
            }
        except FileNotFoundError:
            return {
                "decodable": False,
                "decoded_frames": 0,
                "ffmpeg_stderr": "FFmpeg not found",
                "ffmpeg_returncode": -2,
            }

        stderr = result.stderr
        decodable = result.returncode == 0

        frame_matches = []
        for line in stderr.splitlines():
            if "frame=" in line:
                frame_matches.append(line)

        decoded_frames = 0
        if frame_matches:
            last = frame_matches[-1]
            try:
                decoded_frames = int(last.split("frame=")[1].split()[0])
            except Exception:
                decoded_frames = 0

        return {
            "decodable": decodable,
            "decoded_frames": decoded_frames,
            "ffmpeg_stderr": stderr,
            "ffmpeg_returncode": result.returncode,
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Debug-oriented validator for recovered MP4 files.")
    parser.add_argument("input_file", help="Recovered MP4 file path")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    validator = DebugValidator(args.input_file)
    result = validator.full_validation()

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=" * 60)
        print("Debug Validation Result")
        print("=" * 60)
        for k, v in result.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
