#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feedback mapper for decoder errors.
Parses FFmpeg error messages and maps them back to fragment positions
in the original raw disk image to guide re-reassembly.
"""

import re
from typing import List, Dict, Tuple, Optional


class FeedbackMapper:
    """
    Converts decoder errors into suggestions for which fragments to reconsider.
    """

    def __init__(self, original_image_path: str, ground_truth: Dict = None):
        """
        Args:
            original_image_path: Path to the raw disk image (or None if not used)
            ground_truth: Optional ground truth mapping (JSON dict) for testing.
        """
        self.image_path = original_image_path
        self.ground_truth = ground_truth

    def parse_ffmpeg_errors(self, stderr: str) -> List[Dict[str, any]]:
        """
        Parse FFmpeg stderr output to extract structured error information.

        Args:
            stderr: The stderr string from FFmpeg.

        Returns:
            List of error dicts, each with keys:
                - type (str): e.g., 'missing_ref', 'non_monotonic_timestamp', 'invalid_nal', etc.
                - frame (int or None): frame number if available
                - byte_offset (int or None): approximate byte offset if available
                - raw_message (str)
        """
        errors = []
        # Common patterns
        patterns = [
            (r'missing reference frame', 'missing_ref'),
            (r'non-monotonic timestamp', 'non_monotonic_ts'),
            (r'Invalid NAL unit', 'invalid_nal'),
            (r'Packet loss', 'packet_loss'),
            (r'corrupt', 'corruption'),
            (r'concealing', 'concealment'),
            (r'mmco', 'reference_mgmt'),
            (r'poc', 'poc_unavailable'),
            
        ]
        lines = stderr.split('\n')
        for line in lines:
            line_lower = line.lower()
            err_type = 'unknown'
            frame = None
            for pattern, etype in patterns:
                if re.search(pattern, line_lower):
                    err_type = etype
                    break
            # Extract frame number if present
            frame_match = re.search(r'frame=(\d+)', line_lower)
            if frame_match:
                frame = int(frame_match.group(1))
            errors.append({
                "type": err_type,
                "frame": frame,
                "byte_offset": None,  # FFmpeg rarely gives byte offset, we may approximate later
                "raw_message": line
            })
        return errors

    def map_to_fragments(
        self,
        errors: List[Dict],
        current_fragments: List[Tuple[int, int]],
        total_frames: Optional[int] = None,
    ) -> List[int]:
        """
        Map decoder errors to likely problematic fragment indices.

        Heuristic:
        - If frame numbers are available, map them proportionally into the fragment list.
        - Otherwise, fall back to the last few fragments.
        """
        if not errors or not current_fragments:
            return []

        # Fallback when total frame count is unavailable
        if total_frames is None or total_frames <= 0:
            k = min(3, len(current_fragments))
            return list(range(len(current_fragments) - k, len(current_fragments)))

        indices = set()

        for err in errors:
            frame = err.get("frame")
            if frame is None:
                continue

            ratio = frame / max(total_frames, 1)
            idx = int(ratio * len(current_fragments))
            idx = min(max(idx, 0), len(current_fragments) - 1)
            indices.add(idx)

        if indices:
            return sorted(indices)

        # If no frame-number-bearing errors were found, still return a conservative fallback
        k = min(2, len(current_fragments))
        return list(range(len(current_fragments) - k, len(current_fragments)))

    def get_problematic_regions(self, errors: List[Dict]) -> List[Tuple[int, int]]:
        """
        Higher-level method that returns byte ranges (in the raw image) to rescan.
        Uses the ground truth if provided to simulate accurate mapping.
        For real experiments, you would need a frame-to-offset table from the MP4.

        Args:
            errors: Parsed errors.

        Returns:
            List of (start, end) byte ranges in the raw image.
        """
        # Placeholder: if ground truth is available, you could map frame numbers to
        # source offsets, then find which image fragment contains that offset.
        # Without ground truth, return empty list (no automatic feedback).
        if self.ground_truth:
            # This would require building a reverse index from source offset to image offset.
            # For brevity, we skip detailed implementation.
            pass
        return []
