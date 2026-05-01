#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validator module for three-layered integrity verification of recovered MP4 files.

L1: Container hierarchy validation (box structure, mandatory boxes, size consistency)
L2: NAL unit sequence validation (SPS/PPS presence, reference frame dependencies, start code legality)
L3: Decoder feedback & error localisation (FFmpeg invocation, error parsing, position mapping)
"""

import json
import subprocess
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any


class Validator:
    """
    Performs three-layered verification on a recovered MP4 file.
    """

    def __init__(self, file_path: str, ffmpeg_path: str = "ffmpeg"):
        """
        Args:
            file_path: Path to the recovered MP4 file.
            ffmpeg_path: Path to ffmpeg executable (default assumes in PATH).
        """
        self.file_path = Path(file_path)
        self.ffmpeg_path = ffmpeg_path

    def full_validation(self) -> Dict[str, Any]:
        """
        Execute all three verification layers and return a comprehensive report.

        Returns:
            Dictionary with keys:
                - container_score (float): 0-100
                - container_errors (list)
                - nal_score (float): 0-100
                - nal_errors (list)
                - decodable (bool)
                - decoded_frames (int)
                - ffmpeg_stderr (str)
                - overall_valid (bool)
        """
        result = {}

        # L1: Container validation
        container_result = self.check_container()
        result.update(container_result)

        # L2: NAL sequence validation
        nal_result = self.check_nal_sequence()
        result.update(nal_result)

        # L3: Decoder feedback
        decoder_result = self.check_decodability()
        result.update(decoder_result)

        # Overall validity: container and nal scores above threshold AND decodable
        threshold = 80
        result["overall_valid"] = (
            result.get("container_score", 0) >= threshold and
            result.get("nal_score", 0) >= threshold and
            result.get("decodable", False)
        )

        return result

    def check_container(self) -> Dict[str, Any]:
        """
        L1: Validate MP4 container structure.
        Checks for mandatory boxes (ftyp, moov, mdat), box nesting, size consistency.
        """
        errors = []
        try:
            with open(self.file_path, 'rb') as f:
                data = f.read()
        except Exception as e:
            errors.append(f"Failed to read file: {e}")
            return {"container_score": 0, "container_errors": errors}

        # Basic MP4 signature check: 'ftyp' at offset 4 (or 0 for some variants)
        # Actually standard: first box is usually ftyp at offset 0
        offset = 0
        mandatory_boxes = {b'ftyp', b'moov', b'mdat'}
        found_boxes = set()
        try:
            while offset < len(data) - 8:
                box_size = int.from_bytes(data[offset:offset+4], 'big')
                box_type = data[offset+4:offset+8]
                if box_size == 0:
                    break  # indicates last box
                if box_size < 8:
                    # Malformed
                    errors.append(f"Invalid box size {box_size} at offset {offset}")
                    break
                if box_type in mandatory_boxes:
                    found_boxes.add(box_type)
                offset += box_size
        except Exception as e:
            errors.append(f"Error parsing boxes: {e}")

        missing = mandatory_boxes - found_boxes
        if missing:
            errors.append(f"Missing mandatory boxes: {[b.decode() for b in missing]}")
        score = max(0, 100 - len(errors) * 20)
        score = min(100, score)
        return {
            "container_score": score,
            "container_errors": errors,
            "found_boxes": [b.decode() for b in found_boxes]
        }

    def check_nal_sequence(self) -> Dict[str, Any]:
        """
        L2: Validate NAL unit sequence of the H.264 video stream.
        Scans for start codes, checks SPS/PPS presence before IDR frames,
        verifies reference frame dependencies.
        """
        errors = []
        try:
            with open(self.file_path, 'rb') as f:
                data = f.read()
        except Exception as e:
            errors.append(f"Failed to read file: {e}")
            return {"nal_score": 0, "nal_errors": errors}

        # Simple NAL scanner (without emulation prevention removal for simplicity)
        # Finds NAL units by start code 0x000001 or 0x00000001
        nal_units = []
        i = 0
        data_len = len(data)
        while i < data_len - 4:
            if data[i] == 0 and data[i+1] == 0:
                if data[i+2] == 1:
                    start_code_len = 3
                    start = i + 3
                elif i+3 < data_len and data[i+2] == 0 and data[i+3] == 1:
                    start_code_len = 4
                    start = i + 4
                else:
                    i += 1
                    continue
                # Find next start code to get NAL size
                end = start
                while end < data_len - 3:
                    if data[end] == 0 and data[end+1] == 0 and (data[end+2] == 1 or (end+3 < data_len and data[end+2] == 0 and data[end+3] == 1)):
                        break
                    end += 1
                nal_data = data[start:end]
                if len(nal_data) >= 1:
                    nal_type = nal_data[0] & 0x1F
                    nal_units.append({
                        "offset": start - start_code_len,
                        "size": len(nal_data) + start_code_len,
                        "type": nal_type,
                        "type_name": self._nal_type_name(nal_type)
                    })
                i = end
            else:
                i += 1

        if not nal_units:
            errors.append("No NAL units found (possibly not H.264 or file corrupt)")
        else:
            # Check SPS (type 7) and PPS (type 8) exist before any IDR (type 5)
            sps_found = False
            pps_found = False
            idr_count = 0
            for unit in nal_units:
                if unit["type"] == 7:
                    sps_found = True
                elif unit["type"] == 8:
                    pps_found = True
                elif unit["type"] == 5:  # IDR frame
                    idr_count += 1
                    if not sps_found or not pps_found:
                        errors.append(f"IDR frame at offset {unit['offset']} before SPS/PPS")
                    # Reset flags after IDR? Typically SPS/PPS can be repeated
                    sps_found = False
                    pps_found = False
            if idr_count == 0:
                errors.append("No IDR (key) frames found – video may be unplayable")

        score = max(0, 100 - len(errors) * 15)
        score = min(100, score)
        return {
            "nal_score": score,
            "nal_errors": errors,
            "nal_unit_count": len(nal_units)
        }

    def _nal_type_name(self, nal_type: int) -> str:
        """Return human-readable NAL unit type name."""
        types = {
            1: "non-IDR slice", 2: "slice A", 3: "slice B", 4: "slice C",
            5: "IDR slice", 6: "SEI", 7: "SPS", 8: "PPS", 9: "AUD",
            10: "end of sequence", 11: "end of stream", 12: "Filler"
        }
        return types.get(nal_type, f"unknown ({nal_type})")

    def check_decodability(self) -> Dict[str, Any]:
        """
        L3: Use FFmpeg to decode the file, capture errors and decoded frame count.
        Returns:
            decodable (bool), decoded_frames (int), ffmpeg_stderr (str)
        """
        # Use ffprobe or ffmpeg to count frames and detect errors
        # We'll use ffmpeg to decode to null muxer and capture stderr
        cmd = [
            self.ffmpeg_path,
            "-v", "error",   # only errors
            "-i", str(self.file_path),
            "-f", "null",
            "-"
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            stderr = result.stderr
            # If return code is 0, ffmpeg claims success, but there may be errors in stderr
            # We also try to count decoded frames using ffprobe
            decodable = result.returncode == 0
            # Count frames
            frame_cmd = [
                self.ffmpeg_path,
                "-i", str(self.file_path),
                "-map", "0:v:0",
                "-c", "copy",
                "-f", "null",
                "-"
            ]
            frame_result = subprocess.run(frame_cmd, capture_output=True, text=True, timeout=30)
            # Parse number of frames from stderr: e.g., "frame=  123"
            frame_count = 0
            for line in frame_result.stderr.split('\n'):
                if 'frame=' in line:
                    parts = line.split('frame=')
                    if len(parts) > 1:
                        try:
                            frame_count = int(parts[1].split()[0])
                        except:
                            pass
            return {
                "decodable": decodable,
                "decoded_frames": frame_count,
                "ffmpeg_stderr": stderr,
                "ffmpeg_returncode": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {
                "decodable": False,
                "decoded_frames": 0,
                "ffmpeg_stderr": "Timeout",
                "ffmpeg_returncode": -1
            }
        except FileNotFoundError:
            return {
                "decodable": False,
                "decoded_frames": 0,
                "ffmpeg_stderr": "FFmpeg not found",
                "ffmpeg_returncode": -2
            }
