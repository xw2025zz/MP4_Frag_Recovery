import struct
from typing import Optional, Tuple, List


class AVCCParser:
    """
    Parser for extracting AVC configuration data from fragmented or shuffled
    MP4-derived binary data.

    This implementation is designed for forensic scenarios where the input
    may be a shuffled .dd pool rather than a contiguous MP4 file.
    """

    CONTAINER_BOXES = {
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd",
        b"edts", b"dinf", b"udta", b"meta",
        b"avc1", b"encv", b"hvc1", b"hev1", b"mp4v"
    }

    SAMPLE_ENTRY_BOXES = {
        b"avc1", b"encv", b"hvc1", b"hev1", b"mp4v"
    }

    def __init__(self, data: bytes):
        self.data = data
        self.moov_offset: Optional[int] = None
        self.avcc_offset: Optional[int] = None
        self.avcc_data: Optional[bytes] = None
        self.sps_list: List[bytes] = []
        self.pps_list: List[bytes] = []

    def parse(self) -> bool:
        """
        Parse the input binary and extract SPS/PPS from an avcC box.

        Workflow:
        1. Locate a valid moov box anywhere in the binary by signature scan.
        2. Restrict subsequent parsing to the moov region.
        3. Recursively search for avcC within moov.
        4. Parse SPS/PPS from the AVCDecoderConfigurationRecord.
        """
        moov_offset, moov_payload = self._find_box_by_signature(b"moov")
        if moov_offset is None or moov_payload is None:
            print("No valid moov box found.")
            return False

        self.moov_offset = moov_offset

        moov_payload_start = moov_offset + 8
        moov_payload_end = moov_payload_start + len(moov_payload)

        avcc_offset, avcc_payload = self._find_box_in_region(
            moov_payload_start,
            moov_payload_end,
            b"avcC"
        )
        if avcc_offset is None or avcc_payload is None:
            print("No avcC box found inside moov.")
            return False

        self.avcc_offset = avcc_offset
        self.avcc_data = avcc_payload

        return self._parse_avcc(avcc_payload)

    def _read_box_header(self, offset: int) -> Tuple[int, bytes, int]:
        """
        Read a standard MP4 box header at the given offset.

        Returns:
        - size: box size
        - box_type: 4-byte box type
        - payload_start: offset of the payload
        """
        if offset + 8 > len(self.data):
            return 0, b"", 0

        size = struct.unpack(">I", self.data[offset:offset + 4])[0]
        box_type = self.data[offset + 4:offset + 8]
        payload_start = offset + 8
        return size, box_type, payload_start

    def _find_box_by_signature(
        self,
        target_type: bytes
    ) -> Tuple[Optional[int], Optional[bytes]]:
        """
        Locate a valid MP4 box anywhere in the binary by scanning for its
        4-byte type signature.

        Validation logic:
        - The candidate box must have 4 bytes available before the type field
          for the size field.
        - The decoded size must be at least 8 bytes.
        - The box must fit within the input boundaries.
        - For moov, the payload should begin with a plausible child box header.
        """
        start = 0

        while True:
            idx = self.data.find(target_type, start)
            if idx == -1:
                return None, None

            box_offset = idx - 4
            if box_offset < 0:
                start = idx + 1
                continue

            size = struct.unpack(">I", self.data[box_offset:idx])[0]

            if size < 8:
                start = idx + 1
                continue

            box_end = box_offset + size
            if box_end > len(self.data):
                start = idx + 1
                continue

            payload_start = box_offset + 8
            payload = self.data[payload_start:box_end]

            if target_type == b"moov" and not self._looks_like_moov_payload(payload):
                start = idx + 1
                continue

            return box_offset, payload

    def _looks_like_moov_payload(self, payload: bytes) -> bool:
        """
        Perform a lightweight plausibility check for a moov payload.

        A valid moov box commonly begins with child boxes such as mvhd or trak.
        This check reduces false positives when scanning shuffled binary pools.
        """
        if len(payload) < 8:
            return False

        child_size = struct.unpack(">I", payload[0:4])[0]
        child_type = payload[4:8]

        if child_size < 8 or child_size > len(payload):
            return False

        plausible_children = {b"mvhd", b"trak", b"udta", b"meta"}
        return child_type in plausible_children

    def _find_box_in_region(
        self,
        start: int,
        end: int,
        target_type: bytes
    ) -> Tuple[Optional[int], Optional[bytes]]:
        """
        Recursively search for a target box within a known valid MP4 region.

        Special handling is required for some MP4 structures:
        - stsd: FullBox header (version/flags + entry_count) precedes entries
        - meta: FullBox header (version/flags) precedes child boxes
        - avc1/encv/hvc1/hev1/mp4v: sample entries contain child boxes after
          a fixed sample entry header
        """
        pos = start

        while pos + 8 <= end:
            size, box_type, payload_start = self._read_box_header(pos)

            if size == 0:
                size = end - pos

            if size < 8 or pos + size > end:
                break
            #print(f"DEBUG box @ {pos}: {box_type.decode(errors='ignore')} size={size}")
            if box_type == target_type:
                payload = self.data[payload_start:pos + size]
                return pos, payload

            child_start = payload_start
            child_end = pos + size

            if box_type == b"stsd":
                # stsd payload begins with:
                # version/flags (4 bytes) + entry_count (4 bytes)
                if child_start + 8 <= child_end:
                    inner_offset, inner_payload = self._find_box_in_region(
                        child_start + 8,
                        child_end,
                        target_type
                    )
                    if inner_offset is not None:
                        return inner_offset, inner_payload

            elif box_type == b"meta":
                # meta is a FullBox and starts with version/flags
                if child_start + 4 <= child_end:
                    inner_offset, inner_payload = self._find_box_in_region(
                        child_start + 4,
                        child_end,
                        target_type
                    )
                    if inner_offset is not None:
                        return inner_offset, inner_payload

            elif box_type in self.SAMPLE_ENTRY_BOXES:
                # VisualSampleEntry typically contains a fixed header before
                # nested child boxes such as avcC.
                # For avc1, child boxes commonly begin at pos + 78.
                sample_entry_child_start = payload_start + 78
                if sample_entry_child_start < child_end:
                    inner_offset, inner_payload = self._find_box_in_region(
                        sample_entry_child_start,
                        child_end,
                        target_type
                    )
                    if inner_offset is not None:
                        return inner_offset, inner_payload

            elif box_type in self.CONTAINER_BOXES:
                inner_offset, inner_payload = self._find_box_in_region(
                    child_start,
                    child_end,
                    target_type
                )
                if inner_offset is not None:
                    return inner_offset, inner_payload

            pos += size

        return None, None

    def _parse_avcc(self, data: bytes) -> bool:
        """
        Parse an AVCDecoderConfigurationRecord and extract SPS/PPS.

        Expected structure:
        - configurationVersion
        - AVCProfileIndication
        - profile_compatibility
        - AVCLevelIndication
        - lengthSizeMinusOne
        - numOfSequenceParameterSets
        - SPS entries
        - numOfPictureParameterSets
        - PPS entries
        """
        if len(data) < 8:
            print("avcC payload too small.")
            return False

        if data[0] != 1:
            print("Invalid avcC configurationVersion.")
            return False

        # AVCDecoderConfigurationRecord layout:
        # byte 0: configurationVersion
        # byte 1: AVCProfileIndication
        # byte 2: profile_compatibility
        # byte 3: AVCLevelIndication
        # byte 4: lengthSizeMinusOne
        # byte 5: numOfSequenceParameterSets (lower 5 bits)
        pos = 5
        num_sps = data[pos] & 0x1F
        pos += 1

        sps_list: List[bytes] = []
        for _ in range(num_sps):
            if pos + 2 > len(data):
                print("Unexpected end while reading SPS length.")
                return False

            sps_len = struct.unpack(">H", data[pos:pos + 2])[0]
            pos += 2

            if pos + sps_len > len(data):
                print("Unexpected end while reading SPS payload.")
                return False

            sps_list.append(data[pos:pos + sps_len])
            pos += sps_len

        if pos >= len(data):
            print("Missing PPS count in avcC.")
            return False

        num_pps = data[pos]
        pos += 1

        pps_list: List[bytes] = []
        for _ in range(num_pps):
            if pos + 2 > len(data):
                print("Unexpected end while reading PPS length.")
                return False

            pps_len = struct.unpack(">H", data[pos:pos + 2])[0]
            pos += 2

            if pos + pps_len > len(data):
                print("Unexpected end while reading PPS payload.")
                return False

            pps_list.append(data[pos:pos + pps_len])
            pos += pps_len

        self.sps_list = sps_list
        self.pps_list = pps_list

        if not self.sps_list:
            print("No SPS found in avcC.")
            return False

        if not self.pps_list:
            print("No PPS found in avcC.")
            return False

        return True

    def to_annexb(self) -> bytes:
        """
        Convert extracted SPS and PPS to Annex-B format.

        Output format:
        00 00 00 01 + SPS
        00 00 00 01 + PPS
        """
        out = bytearray()

        for sps in self.sps_list:
            out.extend(b"\x00\x00\x00\x01")
            out.extend(sps)

        for pps in self.pps_list:
            out.extend(b"\x00\x00\x00\x01")
            out.extend(pps)

        return bytes(out)

    def summary(self) -> dict:
        """
        Return a compact summary of the extracted parsing results.
        """
        return {
            "moov_offset": self.moov_offset,
            "avcc_offset": self.avcc_offset,
            "sps_count": len(self.sps_list),
            "pps_count": len(self.pps_list),
            "success": bool(self.sps_list and self.pps_list),
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python parsers/avcc_parser.py <input.dd>")
        sys.exit(1)

    with open(sys.argv[1], "rb") as f:
        data = f.read()

    parser = AVCCParser(data)
    ok = parser.parse()
    print(parser.summary())

    if ok:
        annexb = parser.to_annexb()
        with open("extracted_sps_pps.h264", "wb") as f:
            f.write(annexb)
        print("Wrote extracted_sps_pps.h264")
