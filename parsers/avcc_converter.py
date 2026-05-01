from __future__ import annotations

from typing import List, Dict, Any, Optional


class AVCCConverter:
    """
    Convert MP4/AVCC-style length-prefixed H.264 byte streams into Annex-B format.

    This converter is designed for fragmented MP4-derived mdat payloads where NAL
    units are commonly stored as:

        [length][nal bytes][length][nal bytes]...

    rather than Annex-B start-code format.

    Notes:
    - This is a tolerant parser intended for forensic scanning, not a strict decoder.
    - The converter tries multiple possible NAL length sizes (1, 2, 4 bytes).
    - It can return either:
        1. a fully converted Annex-B byte stream
        2. discovered NAL intervals and metadata
    """

    VALID_NAL_TYPES = set(range(1, 13))

    def __init__(self, data: bytes):
        self.data = data

    def to_annexb(
        self,
        nal_length_size: Optional[int] = None,
        min_valid_nals: int = 1
    ) -> bytes:
        """
        Convert AVCC byte stream to Annex-B byte stream.

        Args:
            nal_length_size:
                If provided, force the NAL length field size (1, 2, or 4 bytes).
                If None, try to auto-detect.
            min_valid_nals:
                Minimum number of valid NALs required before accepting conversion.

        Returns:
            Annex-B formatted byte stream. Returns b"" if conversion fails.
        """
        candidates = [nal_length_size] if nal_length_size else [4, 2, 1]

        best_result = b""
        best_count = 0

        for size in candidates:
            if size not in (1, 2, 4):
                continue

            parsed = self.parse_length_prefixed_stream(size)
            nal_units = parsed["nal_units"]

            if len(nal_units) < min_valid_nals:
                continue

            annexb = bytearray()
            for unit in nal_units:
                annexb.extend(b"\x00\x00\x00\x01")
                annexb.extend(unit["data"])

            if len(nal_units) > best_count:
                best_count = len(nal_units)
                best_result = bytes(annexb)

        return best_result

    def parse_length_prefixed_stream(self, nal_length_size: int) -> Dict[str, Any]:
        """
        Parse a length-prefixed H.264 byte stream.

        Args:
            nal_length_size:
                Number of bytes used for the NAL length field (1, 2, or 4).

        Returns:
            {
                "nal_length_size": int,
                "nal_units": [
                    {
                        "offset": int,
                        "size": int,
                        "nal_type": int,
                        "nal_ref_idc": int,
                        "data": bytes
                    }, ...
                ],
                "success": bool
            }
        """
        if nal_length_size not in (1, 2, 4):
            raise ValueError("nal_length_size must be 1, 2, or 4.")

        nal_units: List[Dict[str, Any]] = []
        cursor = 0
        total = len(self.data)

        while cursor + nal_length_size <= total:
            nal_size = int.from_bytes(
                self.data[cursor: cursor + nal_length_size],
                byteorder="big"
            )
            cursor += nal_length_size

            if nal_size <= 0:
                break

            if cursor + nal_size > total:
                break

            nal_data = self.data[cursor: cursor + nal_size]
            cursor += nal_size

            if not nal_data:
                continue

            nal_header = nal_data[0]
            forbidden_zero_bit = (nal_header >> 7) & 0x01
            nal_ref_idc = (nal_header >> 5) & 0x03
            nal_type = nal_header & 0x1F

            if forbidden_zero_bit != 0:
                continue

            if nal_type not in self.VALID_NAL_TYPES:
                continue

            nal_units.append({
                "offset": cursor - nal_size,
                "size": nal_size,
                "nal_type": nal_type,
                "nal_ref_idc": nal_ref_idc,
                "data": nal_data
            })

        return {
            "nal_length_size": nal_length_size,
            "nal_units": nal_units,
            "success": len(nal_units) > 0
        }

    def detect_best_length_size(self) -> Optional[int]:
        """
        Heuristically detect the most plausible NAL length size.

        Returns:
            1, 2, or 4 if a plausible format is found; otherwise None.
        """
        best_size = None
        best_count = 0

        for size in (4, 2, 1):
            parsed = self.parse_length_prefixed_stream(size)
            count = len(parsed["nal_units"])
            if count > best_count:
                best_count = count
                best_size = size

        return best_size if best_count > 0 else None
