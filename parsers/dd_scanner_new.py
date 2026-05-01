from __future__ import annotations

import os
from typing import List, Dict, Any

from parsers.avcc_converter import AVCCConverter
from parsers.nal_scanner import NALScanner


class DDScanner:
    """
    Scanner for shuffled .dd fragment pools.

    Design principles:
    - All candidate offsets must remain valid with respect to the original .dd byte stream.
    - Therefore, this scanner never replaces the authoritative byte source with converted Annex-B data.
    - Annex-B scanning and AVCC/length-prefixed scanning are both supported,
      but all returned offsets always refer to the original .dd image.

    Improvements in this version:
    - Allow a small gap between adjacent detected NAL units when grouping candidates.
    - Add a block-based fallback path when strict candidate generation returns too few results.
    - Add AVCC-aware evidence at block level for fragmented pools.
    - Preserve original dd offsets in every returned candidate.
    """

    VALID_NAL_TYPES = set(range(1, 13))
    LARGE_FILE_THRESHOLD = 50 * 1024 * 1024
    MIN_MEANINGFUL_FRAGMENT = 1024

    # Allow a small gap between adjacent NAL records while still treating them
    # as belonging to the same candidate fragment.
    MAX_INTER_NAL_GAP = 32

    # Block fallback parameters
    DEFAULT_BLOCK_SIZE = 4096
    BLOCK_FALLBACK_MIN_BLOCKS = 1
    BLOCK_FALLBACK_MIN_NAL_COUNT = 1

    def __init__(self, dd_path: str):
        self.dd_path = dd_path
        self.data = self._read_bytes()
        self.scan_mode: str = "annexb_direct"

    def _read_bytes(self) -> bytes:
        """
        Read the entire .dd file into memory.
        """
        with open(self.dd_path, "rb") as f:
            return f.read()

    def get_active_data(self) -> bytes:
        """
        Return the authoritative data source used for recovery.

        This scanner always returns the original .dd bytes so that all
        candidate offsets remain consistent with the forensic image.
        """
        return self.data

    def scan_candidates(
        self,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Scan the original .dd file for candidate H.264 fragments.

        Strategy:
        1. Run direct Annex-B scan on original bytes.
        2. Run AVCC/length-prefixed scan directly on original bytes.
        3. Compare both candidate sets and choose the better one.
        4. If the chosen result is too small, use block-based fallback.
        5. If still nothing useful is found, use a relaxed Annex-B fallback.
        """
        # Step 1: direct Annex-B scan on original dd
        scanner = NALScanner(self.data)
        nal_units = scanner.scan()

        annexb_candidates = self._group_nals_into_candidates(
            nal_units=nal_units,
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr
        )

        # Step 2: AVCC scan directly on original dd
        avcc_candidates = self._scan_avcc_candidates_in_original_data(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr
        )

        # Step 3: score both sets
        annexb_score = self._score_candidate_set(annexb_candidates)
        avcc_score = self._score_candidate_set(avcc_candidates)

        chosen: List[Dict[str, Any]] = []

        # Large files: give AVCC a better chance if competitive
        if len(self.data) > self.LARGE_FILE_THRESHOLD:
            if avcc_candidates and avcc_score >= annexb_score * 0.8:
                chosen = avcc_candidates
                self.scan_mode = "avcc_original_offsets"
            elif annexb_candidates:
                chosen = annexb_candidates
                self.scan_mode = "annexb_direct"
            elif avcc_candidates:
                chosen = avcc_candidates
                self.scan_mode = "avcc_original_offsets"
        else:
            if avcc_candidates and avcc_score > annexb_score:
                chosen = avcc_candidates
                self.scan_mode = "avcc_original_offsets"
            elif annexb_candidates:
                chosen = annexb_candidates
                self.scan_mode = "annexb_direct"
            elif avcc_candidates:
                chosen = avcc_candidates
                self.scan_mode = "avcc_original_offsets"

        # Step 4: block-based fallback when strict candidates are too few
        strict_candidate_count = len(chosen)
        block_candidates: List[Dict[str, Any]] = []

        if strict_candidate_count < 3:
            block_candidates = self._scan_block_candidates(
                block_size=self.DEFAULT_BLOCK_SIZE,
                min_blocks=self.BLOCK_FALLBACK_MIN_BLOCKS,
                min_nal_count=self.BLOCK_FALLBACK_MIN_NAL_COUNT,
            )

            print(f"[DEBUG dd_scanner] strict_candidate_count = {strict_candidate_count}")
            print(f"[DEBUG dd_scanner] block_candidate_count = {len(block_candidates)}")

            # Force block fallback when strict candidates are too few.
            # This favors recall over precision.
            if block_candidates:
                chosen = block_candidates
                self.scan_mode = "block_fallback"

        # Step 5: relaxed fallback if no candidates were found at all
        if not chosen:
            relaxed_candidates = self._group_nals_into_candidates(
                nal_units=nal_units,
                min_nal_count=1,
                min_fragment_size=16,
                require_sps_or_idr=False
            )
            if relaxed_candidates:
                chosen = relaxed_candidates
                self.scan_mode = "annexb_direct_relaxed"
            else:
                self.scan_mode = "no_h264_detected"

        for idx, candidate in enumerate(chosen, start=1):
            candidate["candidate_id"] = idx
            candidate["scan_mode"] = self.scan_mode

        return chosen

    def carve_candidates(
        self,
        output_dir: str,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Scan and carve candidate fragments to disk using original .dd offsets.
        """
        os.makedirs(output_dir, exist_ok=True)

        candidates = self.scan_candidates(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr
        )

        source_data = self.get_active_data()

        for candidate in candidates:
            start = candidate["start_offset"]
            end = candidate["end_offset"]
            candidate_bytes = source_data[start:end]

            output_name = f"candidate_{candidate['candidate_id']:03d}.bin"
            output_path = os.path.join(output_dir, output_name)

            with open(output_path, "wb") as f:
                f.write(candidate_bytes)

            candidate["output_path"] = output_path

        return candidates

    def _count_avcc_units_in_block(self, block: bytes) -> Dict[str, Any]:
        """
        Count plausible AVCC / length-prefixed H.264 NAL units inside one block.

        This is a lightweight local parser used only for block-level fallback.
        It does not require global continuity across the whole dd image.
        """
        pos = 0
        data_len = len(block)

        count = 0
        contains_sps = False
        contains_pps = False
        contains_idr = False

        while pos + 4 <= data_len:
            length = int.from_bytes(block[pos:pos + 4], "big")

            if length <= 0 or length > data_len - pos - 4:
                pos += 1
                continue

            nalu_start = pos + 4
            nalu_end = nalu_start + length
            if nalu_end > data_len:
                pos += 1
                continue

            nal_data = block[nalu_start:nalu_end]
            if not nal_data:
                pos += 1
                continue

            nal_header = nal_data[0]
            forbidden_zero_bit = (nal_header >> 7) & 0x01
            nal_type = nal_header & 0x1F

            if forbidden_zero_bit == 0 and nal_type in self.VALID_NAL_TYPES:
                count += 1
                if nal_type == 7:
                    contains_sps = True
                elif nal_type == 8:
                    contains_pps = True
                elif nal_type == 5:
                    contains_idr = True

                pos = nalu_end
            else:
                pos += 1

        return {
            "avcc_nal_count": count,
            "avcc_contains_sps": contains_sps,
            "avcc_contains_pps": contains_pps,
            "avcc_contains_idr": contains_idr,
        }

    def scan_blocks(
        self,
        block_size: int = 4096
    ) -> List[Dict[str, Any]]:
        """
        Split the .dd file into fixed-size blocks and scan each block
        independently using both Annex-B and AVCC-local evidence.
        """
        results: List[Dict[str, Any]] = []

        block_index = 0
        for start in range(0, len(self.data), block_size):
            end = min(start + block_size, len(self.data))
            block = self.data[start:end]

            # Annex-B evidence
            annexb_scanner = NALScanner(block)
            annexb_nal_units = annexb_scanner.scan()

            annexb_contains_sps = any(unit["nal_type"] == 7 for unit in annexb_nal_units)
            annexb_contains_pps = any(unit["nal_type"] == 8 for unit in annexb_nal_units)
            annexb_contains_idr = any(unit["nal_type"] == 5 for unit in annexb_nal_units)

            # AVCC-local evidence
            avcc_info = self._count_avcc_units_in_block(block)

            results.append({
                "block_index": block_index,
                "start_offset": start,
                "end_offset": end,
                "size": end - start,

                "nal_count": len(annexb_nal_units),
                "contains_sps": annexb_contains_sps,
                "contains_pps": annexb_contains_pps,
                "contains_idr": annexb_contains_idr,

                "avcc_nal_count": avcc_info["avcc_nal_count"],
                "avcc_contains_sps": avcc_info["avcc_contains_sps"],
                "avcc_contains_pps": avcc_info["avcc_contains_pps"],
                "avcc_contains_idr": avcc_info["avcc_contains_idr"],
            })

            block_index += 1

        return results

    def _scan_block_candidates(
        self,
        block_size: int = 4096,
        min_blocks: int = 1,
        min_nal_count: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Build fallback candidates by aggregating adjacent evidence-bearing blocks.

        This method is intentionally weaker than the strict Annex-B / AVCC paths.
        Its goal is recall rather than precision.

        A block is considered interesting if:
        - it contains Annex-B NAL evidence, or
        - it contains AVCC-local NAL evidence.
        """
        blocks = self.scan_blocks(block_size=block_size)
        if not blocks:
            return []

        interesting_blocks: List[Dict[str, Any]] = []
        for block in blocks:
            if (
                block["nal_count"] >= min_nal_count
                or block["contains_sps"]
                or block["contains_pps"]
                or block["contains_idr"]
                or block.get("avcc_nal_count", 0) >= min_nal_count
                or block.get("avcc_contains_sps", False)
                or block.get("avcc_contains_pps", False)
                or block.get("avcc_contains_idr", False)
            ):
                interesting_blocks.append(block)

        if not interesting_blocks:
            return []

        candidates: List[Dict[str, Any]] = []
        current_group: List[Dict[str, Any]] = [interesting_blocks[0]]

        for prev, curr in zip(interesting_blocks, interesting_blocks[1:]):
            # Merge adjacent blocks with no gap between them
            if curr["start_offset"] == prev["end_offset"]:
                current_group.append(curr)
            else:
                candidate = self._build_block_candidate(current_group)
                if len(current_group) >= min_blocks:
                    candidates.append(candidate)
                current_group = [curr]

        if current_group and len(current_group) >= min_blocks:
            candidates.append(self._build_block_candidate(current_group))

        return candidates

    def _build_block_candidate(self, block_group: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Build a candidate fragment from a sequence of adjacent evidence-bearing blocks.
        """
        start_offset = block_group[0]["start_offset"]
        end_offset = block_group[-1]["end_offset"]
        size = end_offset - start_offset

        contains_sps = any(
            block["contains_sps"] or block.get("avcc_contains_sps", False)
            for block in block_group
        )
        contains_pps = any(
            block["contains_pps"] or block.get("avcc_contains_pps", False)
            for block in block_group
        )
        contains_idr = any(
            block["contains_idr"] or block.get("avcc_contains_idr", False)
            for block in block_group
        )

        nal_count = sum(
            max(block["nal_count"], block.get("avcc_nal_count", 0))
            for block in block_group
        )

        return {
            "start_offset": start_offset,
            "end_offset": end_offset,
            "size": size,
            "nal_count": nal_count,
            "contains_sps": contains_sps,
            "contains_pps": contains_pps,
            "contains_idr": contains_idr,
            "source": "block_fallback",
            "block_count": len(block_group),
            "blocks": block_group,
        }

    def _scan_avcc_candidates_in_original_data(
        self,
        min_nal_count: int,
        min_fragment_size: int,
        require_sps_or_idr: bool
    ) -> List[Dict[str, Any]]:
        """
        Scan the original .dd bytes for AVCC / length-prefixed H.264 candidates.

        This parser works directly on the original byte stream so that all
        candidate offsets remain valid for later recovery.

        Each detected unit is recorded as:
        - offset: original dd offset of the 4-byte length field
        - size: total AVCC record size = 4-byte length prefix + NAL payload
        """
        data = self.data
        data_len = len(data)
        candidates: List[Dict[str, Any]] = []

        pos = 0
        current_group: List[Dict[str, Any]] = []

        while pos + 4 <= data_len:
            length = int.from_bytes(data[pos:pos + 4], "big")

            # Invalid length breaks the current group and triggers resync.
            if length <= 0 or length > data_len - pos - 4:
                if current_group:
                    candidate = self._build_candidate(current_group)
                    if self._accept_candidate(
                        candidate,
                        min_nal_count=min_nal_count,
                        min_fragment_size=min_fragment_size,
                        require_sps_or_idr=require_sps_or_idr
                    ):
                        candidates.append(candidate)
                    current_group = []
                pos += 1
                continue

            nalu_start = pos + 4
            nalu_end = nalu_start + length

            if nalu_end > data_len:
                if current_group:
                    candidate = self._build_candidate(current_group)
                    if self._accept_candidate(
                        candidate,
                        min_nal_count=min_nal_count,
                        min_fragment_size=min_fragment_size,
                        require_sps_or_idr=require_sps_or_idr
                    ):
                        candidates.append(candidate)
                    current_group = []
                pos += 1
                continue

            nal_data = data[nalu_start:nalu_end]
            if not nal_data:
                if current_group:
                    candidate = self._build_candidate(current_group)
                    if self._accept_candidate(
                        candidate,
                        min_nal_count=min_nal_count,
                        min_fragment_size=min_fragment_size,
                        require_sps_or_idr=require_sps_or_idr
                    ):
                        candidates.append(candidate)
                    current_group = []
                pos += 1
                continue

            nal_header = nal_data[0]
            forbidden_zero_bit = (nal_header >> 7) & 0x01
            nal_ref_idc = (nal_header >> 5) & 0x03
            nal_type = nal_header & 0x1F

            # Require a plausible H.264 NAL header.
            if forbidden_zero_bit != 0 or nal_type not in self.VALID_NAL_TYPES:
                if current_group:
                    candidate = self._build_candidate(current_group)
                    if self._accept_candidate(
                        candidate,
                        min_nal_count=min_nal_count,
                        min_fragment_size=min_fragment_size,
                        require_sps_or_idr=require_sps_or_idr
                    ):
                        candidates.append(candidate)
                    current_group = []
                pos += 1
                continue

            unit = {
                "offset": pos,
                "size": 4 + length,
                "nal_type": nal_type,
                "nal_ref_idc": nal_ref_idc,
                "data": nal_data
            }

            if not current_group:
                current_group.append(unit)
            else:
                prev = current_group[-1]
                prev_end = prev["offset"] + prev["size"]

                # Allow a small gap between adjacent AVCC records.
                if 0 <= pos - prev_end <= self.MAX_INTER_NAL_GAP:
                    current_group.append(unit)
                else:
                    candidate = self._build_candidate(current_group)
                    if self._accept_candidate(
                        candidate,
                        min_nal_count=min_nal_count,
                        min_fragment_size=min_fragment_size,
                        require_sps_or_idr=require_sps_or_idr
                    ):
                        candidates.append(candidate)
                    current_group = [unit]

            pos = nalu_end

        if current_group:
            candidate = self._build_candidate(current_group)
            if self._accept_candidate(
                candidate,
                min_nal_count=min_nal_count,
                min_fragment_size=min_fragment_size,
                require_sps_or_idr=require_sps_or_idr
            ):
                candidates.append(candidate)

        return candidates

    def _looks_like_avcc(self, min_valid_nals: int) -> bool:
        """
        Heuristically test whether the .dd file plausibly contains AVCC-style
        H.264 data. Diagnostic only.
        """
        try:
            converter = AVCCConverter(self.data)
            converted = converter.to_annexb(min_valid_nals=min_valid_nals)
            return bool(converted)
        except Exception:
            return False

    def _group_nals_into_candidates(
        self,
        nal_units: List[Dict[str, Any]],
        min_nal_count: int,
        min_fragment_size: int,
        require_sps_or_idr: bool
    ) -> List[Dict[str, Any]]:
        """
        Group consecutive Annex-B NAL units into candidate fragments.

        A small inter-NAL gap is tolerated to improve robustness on fragmented pools.
        """
        candidates: List[Dict[str, Any]] = []
        current_group: List[Dict[str, Any]] = []

        for unit in nal_units:
            if not current_group:
                current_group.append(unit)
                continue

            prev = current_group[-1]
            prev_end = prev["offset"] + prev["size"]

            # Allow a small gap instead of requiring perfect contiguity.
            if 0 <= unit["offset"] - prev_end <= self.MAX_INTER_NAL_GAP:
                current_group.append(unit)
            else:
                candidate = self._build_candidate(current_group)
                if self._accept_candidate(
                    candidate,
                    min_nal_count=min_nal_count,
                    min_fragment_size=min_fragment_size,
                    require_sps_or_idr=require_sps_or_idr
                ):
                    candidates.append(candidate)

                current_group = [unit]

        if current_group:
            candidate = self._build_candidate(current_group)
            if self._accept_candidate(
                candidate,
                min_nal_count=min_nal_count,
                min_fragment_size=min_fragment_size,
                require_sps_or_idr=require_sps_or_idr
            ):
                candidates.append(candidate)

        return candidates

    def _build_candidate(self, nal_group: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Build a candidate fragment dictionary from a continuous or near-continuous NAL group.
        """
        start_offset = nal_group[0]["offset"]
        end_offset = nal_group[-1]["offset"] + nal_group[-1]["size"]
        size = end_offset - start_offset

        contains_sps = any(unit["nal_type"] == 7 for unit in nal_group)
        contains_pps = any(unit["nal_type"] == 8 for unit in nal_group)
        contains_idr = any(unit["nal_type"] == 5 for unit in nal_group)

        return {
            "start_offset": start_offset,
            "end_offset": end_offset,
            "size": size,
            "nal_count": len(nal_group),
            "contains_sps": contains_sps,
            "contains_pps": contains_pps,
            "contains_idr": contains_idr,
            "nal_units": nal_group
        }

    def _accept_candidate(
        self,
        candidate: Dict[str, Any],
        min_nal_count: int,
        min_fragment_size: int,
        require_sps_or_idr: bool
    ) -> bool:
        """
        Apply acceptance rules to a candidate fragment.
        """
        if candidate["nal_count"] < min_nal_count:
            return False

        if candidate["size"] < min_fragment_size:
            return False

        if require_sps_or_idr:
            if not (
                candidate["contains_sps"]
                or candidate["contains_pps"]
                or candidate["contains_idr"]
            ):
                return False

        return True

    def _score_candidate_set(self, candidates: List[Dict[str, Any]]) -> float:
        """
        Score an entire candidate set.

        Purpose:
        - prefer candidates with SPS/PPS/IDR
        - prefer larger and denser fragments
        - penalize tiny fragments
        """
        if not candidates:
            return 0.0

        score = 0.0

        for c in candidates:
            size = c["size"]
            nal_count = c["nal_count"]

            signal = (
                int(c["contains_sps"]) +
                int(c["contains_pps"]) +
                int(c["contains_idr"])
            )

            score += signal * 5
            score += min(nal_count, 20) * 0.5
            score += min(size / 4096, 20)

            if size < self.MIN_MEANINGFUL_FRAGMENT:
                score -= 3

        return score


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python parsers/dd_scanner_new.py <image.dd>")
        sys.exit(1)

    test_dd = sys.argv[1]

    if os.path.exists(test_dd):
        scanner = DDScanner(test_dd)

        print("=== Block Scan ===")
        blocks = scanner.scan_blocks(block_size=4096)
        for block in blocks[:10]:
            print(block)

        print("\n=== Candidate Scan ===")
        candidates = scanner.scan_candidates(
            min_nal_count=2,
            min_fragment_size=32,
            require_sps_or_idr=False
        )

        print("scan_mode:", scanner.scan_mode)

        candidate_summary = []
        for candidate in candidates[:20]:
            candidate_summary.append({
                "candidate_id": candidate.get("candidate_id"),
                "start_offset": candidate["start_offset"],
                "end_offset": candidate["end_offset"],
                "size": candidate["size"],
                "nal_count": candidate["nal_count"],
                "contains_sps": candidate["contains_sps"],
                "contains_pps": candidate["contains_pps"],
                "contains_idr": candidate["contains_idr"],
                "scan_mode": candidate.get("scan_mode"),
                "source": candidate.get("source", "strict"),
                "block_count": candidate.get("block_count"),
            })

        print(json.dumps(candidate_summary, indent=2))

        print("\n=== Carving Candidates ===")
        carved_output_dir = os.path.join(
            os.path.dirname(test_dd),
            "carved_candidates"
        )

        carved = scanner.carve_candidates(
            output_dir=carved_output_dir,
            min_nal_count=2,
            min_fragment_size=32,
            require_sps_or_idr=False
        )
        print(f"Carved {len(carved)} candidates to {carved_output_dir}/")
    else:
        print(f"Test .dd file not found: {test_dd}")
