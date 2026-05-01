from __future__ import annotations

from typing import List, Dict, Any


class NALScanner:
    """
    H.264 NAL unit scanner.

    This scanner assumes Annex-B style byte stream format and detects
    NAL units by locating start codes:
        - 0x000001
        - 0x00000001

    Returned fields for each NAL unit:
        {
            'offset': int,
            'size': int,
            'start_code_size': int,
            'nal_header_offset': int,
            'nal_type': int,
            'nal_ref_idc': int,
            'is_keyframe': bool
        }
    """

    # Common H.264 NAL unit types
    NAL_TYPE_UNSPECIFIED = 0
    NAL_TYPE_SLICE = 1
    NAL_TYPE_DPA = 2
    NAL_TYPE_DPB = 3
    NAL_TYPE_DPC = 4
    NAL_TYPE_IDR = 5
    NAL_TYPE_SEI = 6
    NAL_TYPE_SPS = 7
    NAL_TYPE_PPS = 8
    NAL_TYPE_AUD = 9
    NAL_TYPE_END_SEQUENCE = 10
    NAL_TYPE_END_STREAM = 11
    NAL_TYPE_FILLER = 12

    VALID_NAL_TYPES = set(range(1, 13))

    def __init__(self, data: bytes):
        self.data = data

    def scan(self) -> List[Dict[str, Any]]:
        """
        Scan all NAL units in the byte stream.

        Returns:
            A list of dictionaries, each containing:
                - offset: start offset of the NAL start code
                - size: total size of this NAL unit including start code
                - start_code_size: 3 or 4
                - nal_header_offset: offset of NAL header byte
                - nal_type: H.264 NAL type
                - nal_ref_idc: nal_ref_idc value from header
                - is_keyframe: True if IDR / SPS / PPS
        """
        start_codes = self._find_start_codes()
        nal_units: List[Dict[str, Any]] = []

        if not start_codes:
            return nal_units

        for i, sc in enumerate(start_codes):
            nal_start = sc["offset"]
            start_code_size = sc["size"]
            nal_header_offset = nal_start + start_code_size

            # Determine NAL end
            if i < len(start_codes) - 1:
                nal_end = start_codes[i + 1]["offset"]
            else:
                nal_end = len(self.data)

            # Validate bounds
            if nal_header_offset >= nal_end or nal_header_offset >= len(self.data):
                continue

            nal_header = self.data[nal_header_offset]

            forbidden_zero_bit = (nal_header >> 7) & 0x01
            nal_ref_idc = (nal_header >> 5) & 0x03
            nal_type = nal_header & 0x1F

            # Basic legality check
            if forbidden_zero_bit != 0:
                continue

            if nal_type not in self.VALID_NAL_TYPES:
                # keep tolerant behavior: skip invalid NAL types
                continue

            nal_size = nal_end - nal_start

            nal_units.append({
                "offset": nal_start,
                "size": nal_size,
                "start_code_size": start_code_size,
                "nal_header_offset": nal_header_offset,
                "nal_type": nal_type,
                "nal_ref_idc": nal_ref_idc,
                "is_keyframe": self._is_keyframe_related(nal_type)
            })

        return nal_units

    @staticmethod
    def remove_emulation_prevention(data: bytes) -> bytes:
        """
        Remove emulation prevention bytes (0x03) from RBSP-like data.

        Rule:
        If the pattern 00 00 03 occurs, the 0x03 is removed.

        Example:
            00 00 03 01 -> 00 00 01
            00 00 03 00 -> 00 00 00
        """
        if not data:
            return data

        output = bytearray()
        i = 0
        length = len(data)

        while i < length:
            if i + 2 < length and data[i] == 0x00 and data[i + 1] == 0x00 and data[i + 2] == 0x03:
                output.extend([0x00, 0x00])
                i += 3
            else:
                output.append(data[i])
                i += 1

        return bytes(output)

    def extract_rbsp(self, nal_unit: Dict[str, Any]) -> bytes:
        """
        Extract RBSP bytes from one scanned NAL unit.

        Returned data excludes:
            - start code
            - NAL header

        Returned data also removes emulation prevention bytes.
        """
        payload_start = nal_unit["nal_header_offset"] + 1
        payload_end = nal_unit["offset"] + nal_unit["size"]

        if payload_start >= payload_end or payload_end > len(self.data):
            return b""

        raw_payload = self.data[payload_start:payload_end]
        return self.remove_emulation_prevention(raw_payload)

    def count_types(self) -> Dict[int, int]:
        """
        Count how many NAL units exist for each nal_type.
        """
        counts: Dict[int, int] = {}
        for unit in self.scan():
            nal_type = unit["nal_type"]
            counts[nal_type] = counts.get(nal_type, 0) + 1
        return counts

    def has_sps_pps(self) -> bool:
        """
        Check whether both SPS and PPS appear in the stream.
        """
        found_sps = False
        found_pps = False

        for unit in self.scan():
            if unit["nal_type"] == self.NAL_TYPE_SPS:
                found_sps = True
            elif unit["nal_type"] == self.NAL_TYPE_PPS:
                found_pps = True

            if found_sps and found_pps:
                return True

        return False

    def has_idr(self) -> bool:
        """
        Check whether an IDR frame exists in the stream.
        """
        for unit in self.scan():
            if unit["nal_type"] == self.NAL_TYPE_IDR:
                return True
        return False

    def _find_start_codes(self) -> List[Dict[str, int]]:
        """
        Find all Annex-B start codes in the byte stream.

        Returns:
            A list like:
                [
                    {'offset': 123, 'size': 4},
                    {'offset': 456, 'size': 3},
                    ...
                ]
        """
        start_codes: List[Dict[str, int]] = []
        i = 0
        n = len(self.data)

        while i < n - 3:
            # 4-byte start code: 00 00 00 01
            if i + 3 < n and self.data[i] == 0x00 and self.data[i + 1] == 0x00 and self.data[i + 2] == 0x00 and self.data[i + 3] == 0x01:
                start_codes.append({"offset": i, "size": 4})
                i += 4
                continue

            # 3-byte start code: 00 00 01
            if i + 2 < n and self.data[i] == 0x00 and self.data[i + 1] == 0x00 and self.data[i + 2] == 0x01:
                start_codes.append({"offset": i, "size": 3})
                i += 3
                continue

            i += 1

        return start_codes

    @staticmethod
    def _is_keyframe_related(nal_type: int) -> bool:
        """
        Determine whether this NAL unit is keyframe-related.

        For forensic scanning, SPS/PPS/IDR are treated as strong indicators
        of decodable / structurally important video fragments.
        """
        return nal_type in {5, 7, 8}


if __name__ == "__main__":
    # Simple standalone test
    sample = (
        b"\x00\x00\x00\x01\x67\x64\x00\x1f"
        b"\x00\x00\x00\x01\x68\xee\x06\xf2"
        b"\x00\x00\x01\x65\x88\x84\x21\xa0"
    )

    scanner = NALScanner(sample)
    nal_units = scanner.scan()

    print("Detected NAL units:")
    for unit in nal_units:
        print(unit)

    print("\nType counts:")
    print(scanner.count_types())

    print("\nHas SPS+PPS:", scanner.has_sps_pps())
    print("Has IDR:", scanner.has_idr())
