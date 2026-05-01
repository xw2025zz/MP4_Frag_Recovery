import os
import json
import hashlib
import subprocess
from datetime import datetime
from typing import List, Dict, Optional, Any


class MP4BoxParser:
    """
    MP4 container parser for forensic dataset construction and structural analysis.

    Supported capabilities:
    - Parse top-level MP4 boxes
    - Parse recursive MP4 box tree
    - Locate ftyp / moov / mdat boxes
    - Determine moov position (head / tail)
    - Read mdat box or mdat payload
    - Export ffprobe / MP4Box metadata artefacts
    - Extract stco/co64 chunk offsets
    - Extract stsz sample size table

    Notes:
    - The top-level parser is used for dataset generation.
    - The recursive parser is used for deeper structural analysis.
    """

    CONTAINER_BOX_TYPES = {
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts",
        b"dinf", b"udta", b"mvex", b"moof", b"traf", b"mfra",
        b"skip", b"meta",
    }

    FULL_BOX_TYPES = {
        b"mvhd", b"tkhd", b"mdhd", b"hdlr", b"vmhd", b"smhd",
        b"dref", b"stsd", b"stts", b"ctts", b"stsc", b"stsz",
        b"stco", b"co64", b"stss", b"elst", b"meta",
    }

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file_size = os.path.getsize(file_path)
        self.boxes: List[Dict[str, Any]] = []
        self.tree: Optional[Dict[str, Any]] = None

    # =========================================================
    # Primitive file readers
    # =========================================================
    def _read_file_bytes(self) -> bytes:
        """
        Read the entire file as bytes.
        """
        with open(self.file_path, "rb") as f:
            return f.read()

    @staticmethod
    def _u32(buf: bytes, offset: int) -> int:
        """
        Read a big-endian unsigned 32-bit integer from a byte buffer.
        """
        return int.from_bytes(buf[offset:offset + 4], byteorder="big")

    @staticmethod
    def _u64(buf: bytes, offset: int) -> int:
        """
        Read a big-endian unsigned 64-bit integer from a byte buffer.
        """
        return int.from_bytes(buf[offset:offset + 8], byteorder="big")

    # =========================================================
    # Top-level parsing (used for dataset construction)
    # =========================================================
    def parse(self) -> List[Dict[str, Any]]:
        """
        Parse top-level boxes in the MP4 file.
        """
        self.boxes = []

        with open(self.file_path, "rb") as f:
            offset = 0

            while offset < self.file_size:
                f.seek(offset)
                header = f.read(8)

                if len(header) < 8:
                    break

                size = int.from_bytes(header[:4], byteorder="big")
                box_type = header[4:8].decode("latin1", errors="replace")
                header_size = 8

                if size == 0:
                    size = self.file_size - offset
                elif size == 1:
                    large_size_bytes = f.read(8)
                    if len(large_size_bytes) < 8:
                        break
                    size = int.from_bytes(large_size_bytes, byteorder="big")
                    header_size = 16

                if size < header_size:
                    break

                if offset + size > self.file_size:
                    size = self.file_size - offset

                self.boxes.append({
                    "type": box_type,
                    "offset": offset,
                    "size": size,
                    "header_size": header_size
                })

                offset += size

        return self.boxes

    def get_boxes(self) -> List[Dict[str, Any]]:
        """
        Return parsed top-level boxes. Parse first if needed.
        """
        if not self.boxes:
            self.parse()
        return self.boxes

    def find_box(self, box_type: str) -> Optional[Dict[str, Any]]:
        """
        Return the first top-level box of the given type.
        """
        if not self.boxes:
            self.parse()

        for box in self.boxes:
            if box["type"] == box_type:
                return box
        return None

    def find_all_boxes(self, box_type: str) -> List[Dict[str, Any]]:
        """
        Return all top-level boxes of the given type.
        """
        if not self.boxes:
            self.parse()

        return [box for box in self.boxes if box["type"] == box_type]

    # =========================================================
    # Recursive box-tree parsing
    # =========================================================
    def parse_tree(self, offset: int = 0, end: Optional[int] = None) -> Dict[str, Any]:
        """
        Recursively parse the MP4 box tree.

        Returns:
            A synthetic root node containing all parsed child boxes.
        """
        data = self._read_file_bytes()

        if end is None:
            end = len(data)

        root = {
            "type": b"root",
            "offset": offset,
            "size": end - offset,
            "header_size": 0,
            "children": []
        }

        cursor = offset

        while cursor + 8 <= end:
            box = self._parse_one_box(data, cursor, end)
            if box is None:
                cursor += 1
                continue

            root["children"].append(box)

            next_cursor = box["offset"] + box["size"]
            if next_cursor <= cursor:
                cursor += 1
            else:
                cursor = next_cursor

        self.tree = root
        return root

    def _parse_one_box(self, data: bytes, offset: int, limit: int) -> Optional[Dict[str, Any]]:
        """
        Parse a single MP4 box with basic fault tolerance.
        """
        if offset + 8 > limit or offset + 8 > len(data):
            return None

        try:
            size = self._u32(data, offset)
            box_type = data[offset + 4:offset + 8]
        except Exception:
            return None

        if len(box_type) != 4:
            return None

        header_size = 8
        real_size = size

        if size == 1:
            if offset + 16 > limit or offset + 16 > len(data):
                return None
            real_size = self._u64(data, offset + 8)
            header_size = 16
        elif size == 0:
            real_size = limit - offset

        if real_size < header_size:
            return None

        box_end = offset + real_size
        if box_end > limit:
            real_size = limit - offset
            box_end = limit
            if real_size < header_size:
                return None

        box: Dict[str, Any] = {
            "type": box_type,
            "offset": offset,
            "size": real_size,
            "header_size": header_size,
            "children": []
        }

        if box_type in self.FULL_BOX_TYPES and offset + header_size + 4 <= box_end:
            box["version"] = data[offset + header_size]
            box["flags"] = data[offset + header_size + 1: offset + header_size + 4]

        if box_type in self.CONTAINER_BOX_TYPES:
            child_start = offset + header_size

            # meta is a FullBox with extra version/flags before child boxes
            if box_type == b"meta" and child_start + 4 <= box_end:
                child_start += 4

            child_cursor = child_start

            while child_cursor + 8 <= box_end:
                child_box = self._parse_one_box(data, child_cursor, box_end)
                if child_box is None:
                    child_cursor += 1
                    continue

                box["children"].append(child_box)

                next_cursor = child_box["offset"] + child_box["size"]
                if next_cursor <= child_cursor:
                    child_cursor += 1
                else:
                    child_cursor = next_cursor

        return box

    def find_box_recursive(self, box_type: bytes) -> List[Dict[str, Any]]:
        """
        Find all boxes of a given type in the recursive box tree.
        """
        if self.tree is None:
            self.parse_tree()

        results: List[Dict[str, Any]] = []
        if self.tree is not None:
            self._collect_box_type(self.tree, box_type, results)
        return results

    def _collect_box_type(
        self,
        box: Dict[str, Any],
        box_type: bytes,
        results: List[Dict[str, Any]]
    ) -> None:
        """
        Recursively collect boxes of the target type.
        """
        if box.get("type") == box_type:
            results.append(box)

        for child in box.get("children", []):
            self._collect_box_type(child, box_type, results)

    # =========================================================
    # Structural helpers
    # =========================================================
    def get_moov_position(self) -> str:
        """
        Determine whether moov is at the head or tail relative to mdat.
        """
        moov = self.find_box("moov")
        mdat = self.find_box("mdat")

        if not moov:
            return "missing"
        if not mdat:
            return "unknown"

        return "head" if moov["offset"] < mdat["offset"] else "tail"

    def get_mdat_range(self) -> Dict[str, Optional[int]]:
        """
        Return the byte range of the entire mdat box.
        """
        mdat = self.find_box("mdat")
        if not mdat:
            return {"start": None, "end": None}

        return {
            "start": mdat["offset"],
            "end": mdat["offset"] + mdat["size"] - 1
        }

    def get_mdat_payload_range(self) -> Dict[str, Optional[int]]:
        """
        Return the byte range of the mdat payload only, excluding the header.
        """
        mdat = self.find_box("mdat")
        if not mdat:
            return {"start": None, "end": None}

        payload_start = mdat["offset"] + mdat["header_size"]
        payload_end = mdat["offset"] + mdat["size"] - 1

        return {
            "start": payload_start,
            "end": payload_end
        }

    def extract_stco(self) -> List[int]:
        """
        Extract chunk offsets from stco and co64 boxes.

        Returns:
            A combined list of chunk offsets.
        """
        offsets: List[int] = []

        for box in self.find_box_recursive(b"stco"):
            offsets.extend(self._parse_stco_box(box))

        for box in self.find_box_recursive(b"co64"):
            offsets.extend(self._parse_co64_box(box))

        return offsets

    def _parse_stco_box(self, box: Dict[str, Any]) -> List[int]:
        """
        Parse a stco box (32-bit chunk offsets).
        """
        data = self._read_file_bytes()
        offsets: List[int] = []

        start = box["offset"]
        end = start + box["size"]
        payload = start + box["header_size"]

        if payload + 8 > end:
            return offsets

        entry_count = self._safe_u32(data, payload + 4, end)
        if entry_count is None:
            return offsets

        cursor = payload + 8
        for _ in range(entry_count):
            value = self._safe_u32(data, cursor, end)
            if value is None:
                break
            offsets.append(value)
            cursor += 4

        return offsets

    def _parse_co64_box(self, box: Dict[str, Any]) -> List[int]:
        """
        Parse a co64 box (64-bit chunk offsets).
        """
        data = self._read_file_bytes()
        offsets: List[int] = []

        start = box["offset"]
        end = start + box["size"]
        payload = start + box["header_size"]

        if payload + 8 > end:
            return offsets

        entry_count = self._safe_u32(data, payload + 4, end)
        if entry_count is None:
            return offsets

        cursor = payload + 8
        for _ in range(entry_count):
            value = self._safe_u64(data, cursor, end)
            if value is None:
                break
            offsets.append(value)
            cursor += 8

        return offsets

    def extract_stsz(self) -> List[int]:
        """
        Extract sample sizes from stsz boxes.

        Returns:
            A list of sample sizes.
        """
        sizes: List[int] = []

        for box in self.find_box_recursive(b"stsz"):
            sizes.extend(self._parse_stsz_box(box))

        return sizes

    def _parse_stsz_box(self, box: Dict[str, Any]) -> List[int]:
        """
        Parse a stsz box (sample size table).
        """
        data = self._read_file_bytes()
        sizes: List[int] = []

        start = box["offset"]
        end = start + box["size"]
        payload = start + box["header_size"]

        if payload + 12 > end:
            return sizes

        sample_size = self._safe_u32(data, payload + 4, end)
        sample_count = self._safe_u32(data, payload + 8, end)

        if sample_size is None or sample_count is None:
            return sizes

        if sample_size != 0:
            return [sample_size] * sample_count

        cursor = payload + 12
        for _ in range(sample_count):
            value = self._safe_u32(data, cursor, end)
            if value is None:
                break
            sizes.append(value)
            cursor += 4

        return sizes

    def _safe_u32(self, data: bytes, offset: int, limit: int) -> Optional[int]:
        """
        Safely read a 32-bit integer within bounds.
        """
        if offset + 4 > limit or offset + 4 > len(data):
            return None
        return self._u32(data, offset)

    def _safe_u64(self, data: bytes, offset: int, limit: int) -> Optional[int]:
        """
        Safely read a 64-bit integer within bounds.
        """
        if offset + 8 > limit or offset + 8 > len(data):
            return None
        return self._u64(data, offset)

    # =========================================================
    # Hashing
    # =========================================================
    @staticmethod
    def sha256_file(file_path: str) -> str:
        """
        Compute SHA-256 hash of a file.
        """
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    # =========================================================
    # Metadata generation
    # =========================================================
    def build_basic_metadata(self, sample_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Build basic metadata for dataset construction.
        """
        if not self.boxes:
            self.parse()

        metadata = {
            "sample_id": sample_id,
            "file_name": os.path.basename(self.file_path),
            "file_size": self.file_size,
            "sha256": self.sha256_file(self.file_path),
            "codec": "unknown",
            "duration": None,
            "fps": None,
            "resolution": None,
            "moov_position": self.get_moov_position(),
            "boxes": self.boxes,
            "mdat_range": self.get_mdat_range(),
            "mdat_payload_range": self.get_mdat_payload_range()
        }

        return metadata

    def save_metadata_json(self, output_path: str, sample_id: Optional[str] = None) -> None:
        """
        Save metadata as JSON.
        """
        metadata = self.build_basic_metadata(sample_id=sample_id)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    # =========================================================
    # Raw byte readers
    # =========================================================
    def read_box_bytes(self, box_type: str) -> Optional[bytes]:
        """
        Read raw bytes of a top-level box.
        """
        box = self.find_box(box_type)
        if not box:
            return None

        with open(self.file_path, "rb") as f:
            f.seek(box["offset"])
            return f.read(box["size"])

    def read_mdat_bytes(self) -> bytes:
        """
        Read the raw bytes of the entire mdat box, including its header.
        """
        mdat = self.find_box("mdat")
        if not mdat:
            raise ValueError("No 'mdat' box found in file.")

        with open(self.file_path, "rb") as f:
            f.seek(mdat["offset"])
            return f.read(mdat["size"])

    def read_mdat_payload_bytes(self) -> bytes:
        """
        Read only the payload of the mdat box, excluding the box header.
        """
        mdat = self.find_box("mdat")
        if not mdat:
            raise ValueError("No 'mdat' box found in file.")

        payload_offset = mdat["offset"] + mdat["header_size"]
        payload_size = mdat["size"] - mdat["header_size"]

        with open(self.file_path, "rb") as f:
            f.seek(payload_offset)
            return f.read(payload_size)

    # =========================================================
    # External tool helpers
    # =========================================================
    def command_exists(self, command: str) -> bool:
        """
        Check whether a command exists in the system PATH.
        """
        result = subprocess.run(
            ["which", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return result.returncode == 0

    def export_ffprobe_json(self, output_path: str) -> None:
        """
        Export full ffprobe metadata as JSON.
        """
        if not self.command_exists("ffprobe"):
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump({"warning": "ffprobe not found"}, f, indent=2)
            return

        cmd = [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            self.file_path
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode == 0:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result.stdout)
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump({"error": result.stderr.strip()}, f, indent=2)

    def export_summary_txt(self, output_path: str) -> None:
        """
        Export a compact human-readable summary using ffprobe if available.
        """
        lines = []
        lines.append("=== Basic Summary ===")
        lines.append(f"Input: {self.file_path}")
        lines.append(f"Generated at: {datetime.now().isoformat()}")
        lines.append("")
        lines.append(f"File size: {self.file_size} bytes")
        lines.append(f"Moov position: {self.get_moov_position()}")
        lines.append(f"mdat range: {self.get_mdat_range()}")
        lines.append(f"mdat payload range: {self.get_mdat_payload_range()}")
        lines.append("")

        if self.command_exists("ffprobe"):
            cmd = [
                "ffprobe",
                "-v", "error",
                "-hide_banner",
                "-show_entries",
                "format=filename,format_name,format_long_name,duration,size,bit_rate",
                "-show_entries",
                "stream=index,codec_type,codec_name,profile,width,height,r_frame_rate,avg_frame_rate,nb_frames",
                "-of", "default=noprint_wrappers=1",
                self.file_path
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            lines.append("=== ffprobe (compact) ===")
            if result.returncode == 0:
                lines.append(result.stdout.strip())
            else:
                lines.append(f"Error: {result.stderr.strip()}")
        else:
            lines.append("Warning: ffprobe not found; compact summary not generated.")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def export_boxes_txt(self, output_path: str) -> None:
        """
        Export MP4 box listing.
        Prefer MP4Box if available; otherwise fall back to parsed top-level boxes.
        """
        if self.command_exists("MP4Box"):
            cmd = ["MP4Box", "-info", self.file_path]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            with open(output_path, "w", encoding="utf-8") as f:
                if result.stdout:
                    f.write(result.stdout)
                else:
                    f.write("Warning: MP4Box produced no output.\n")
            return

        if not self.boxes:
            self.parse()

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("Warning: MP4Box not found; writing top-level parsed boxes instead.\n\n")
            for box in self.boxes:
                f.write(
                    f"type={box['type']}, "
                    f"offset={box['offset']}, "
                    f"size={box['size']}, "
                    f"header_size={box['header_size']}\n"
                )

    def export_meta_artifacts(self, meta_dir: str) -> None:
        """
        Export all metadata artefacts into the sample meta/ directory.
        """
        os.makedirs(meta_dir, exist_ok=True)

        self.export_ffprobe_json(os.path.join(meta_dir, "ffprobe.json"))
        self.export_summary_txt(os.path.join(meta_dir, "summary.txt"))
        self.export_boxes_txt(os.path.join(meta_dir, "boxes.txt"))


# =========================================================
# Convenience functions
# =========================================================
def parse_mp4_boxes(file_path: str) -> List[Dict[str, Any]]:
    """
    Convenience function to parse top-level boxes.
    """
    parser = MP4BoxParser(file_path)
    return parser.parse()


def build_mp4_metadata(file_path: str, sample_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to build basic metadata.
    """
    parser = MP4BoxParser(file_path)
    return parser.build_basic_metadata(sample_id=sample_id)


# =========================================================
# Standalone test
# =========================================================
if __name__ == "__main__":
    test_file = "test/v1.mp4"

    if os.path.exists(test_file):
        parser = MP4BoxParser(test_file)

        print("=== Top-level boxes ===")
        for box in parser.parse():
            print(
                f"{box['type']:>6} | "
                f"offset={box['offset']:<10} "
                f"size={box['size']:<10} "
                f"header_size={box['header_size']}"
            )

        print("\n=== Structural summary ===")
        print("Moov position:", parser.get_moov_position())
        print("MDAT range:", parser.get_mdat_range())
        print("MDAT payload range:", parser.get_mdat_payload_range())

        print("\n=== Recursive parsing ===")
        parser.parse_tree()
        stco_offsets = parser.extract_stco()
        stsz_sizes = parser.extract_stsz()

        print("stco/co64 entries found:", len(stco_offsets))
        print("stsz entries found:", len(stsz_sizes))

        print("\n=== Metadata preview ===")
        metadata = parser.build_basic_metadata(sample_id="video_sample_01")
        print(json.dumps(metadata, indent=2))

        parser.export_meta_artifacts("meta_test")
        print("\nMeta artefacts exported to: meta_test/")
    else:
        print(f"Test file not found: {test_file}")
