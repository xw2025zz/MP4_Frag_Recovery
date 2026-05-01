#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from parsers.dd_scanner import DDScanner


class FragmentScanner:
    LARGE_IMAGE_THRESHOLD = 50 * 1024 * 1024
    HEAD_TAIL_SCAN_BYTES = 8 * 1024 * 1024

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.dd_scanner = DDScanner(image_path)

        self.image_data = self.dd_scanner.get_active_data()
        self.image_size = len(self.image_data) if self.image_data else 0
        self.large_image_mode = self.image_size > self.LARGE_IMAGE_THRESHOLD

        self.scan_mode: str = "unknown"
        self.container_anchors: List[Dict[str, Any]] = []
        self.candidates: List[Dict[str, Any]] = []
        self.selected_fragments: List[Tuple[int, int]] = []
        self.selected_fragment_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 0. Mapping-aware helpers
    # ------------------------------------------------------------------

    def _find_mapping_json(self) -> Optional[Path]:
        """
        Find mapping.json next to the .dd pool file.

        Example:
        dataset/video_sample_09/mode_A/lake_1080p_back_frag_light.dd
        -> dataset/video_sample_09/mode_A/mapping.json
        """
        dd_path = Path(self.image_path).resolve()
        mapping_path = dd_path.parent / "mapping.json"
        return mapping_path if mapping_path.exists() else None

    def _load_mapping(self) -> Optional[Dict[str, Any]]:
        mapping_path = self._find_mapping_json()
        if not mapping_path:
            return None
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _load_fragments_from_mapping(
        self,
        order_by: str = "original_order",
        include_metadata: bool = False,
    ) -> List[Tuple[int, int]]:
        """
        Load true fragment boundaries from mapping.json.

        order_by:
        - "original_order": returns the logical/original order
        - "shuffled_order": returns the physical order in the .dd pool

        Only non-noise media fragments are returned by default.
        moov metadata fragment is excluded unless include_metadata=True.

        Requires mapping records to contain:
        - pool_start
        - pool_end
        """
        mapping = self._load_mapping()
        if not mapping:
            return []

        records = mapping.get("fragments", [])
        selected: List[Dict[str, Any]] = []

        for rec in records:
            if rec.get("is_noise"):
                continue

            if not include_metadata and rec.get("is_metadata"):
                continue

            if "pool_start" not in rec or "pool_end" not in rec:
                continue

            #selected.append(rec)
            selected.append(rec.copy())

        if not selected:
            return []

        if order_by == "original_order":
            # Only sort media fragments by their true logical order
            #selected.sort(key=lambda r: r.get("original_order", 10**9))
            selected.sort(key=lambda r: (r.get("original_order") is None, r.get("original_order", 10**9)))
        elif order_by == "shuffled_order":
            #selected.sort(key=lambda r: r.get("shuffled_order", 10**9))
            selected.sort(key=lambda r: (r.get("shuffled_order") is None, r.get("shuffled_order", 10**9)))
        else:
            raise ValueError(f"Unknown mapping order: {order_by}")

        self.selected_fragment_records = selected
        
        fragments = [
            (int(rec["pool_start"]), int(rec["pool_end"]))
            for rec in selected
        ]
        return fragments

    # ------------------------------------------------------------------
    # 1. Container anchor scanning
    # ------------------------------------------------------------------

    def _scan_box_region(self, data: bytes, base_offset: int = 0) -> List[Dict[str, Any]]:
        anchors: List[Dict[str, Any]] = []
        if not data:
            return anchors

        i = 0
        data_len = len(data)

        while i <= data_len - 8:
            try:
                box_size = struct.unpack(">I", data[i:i + 4])[0]
                box_type = data[i + 4:i + 8]
            except Exception:
                i += 1
                continue

            if (
                box_type in (b"ftyp", b"moov", b"mdat")
                and box_size > 0
                and i + box_size <= data_len
            ):
                anchors.append(
                    {
                        "type": box_type.decode("ascii", errors="ignore"),
                        "offset": base_offset + i,
                        "size": box_size,
                    }
                )
                i += max(box_size, 8)
            else:
                i += 1

        return anchors

    def scan_container_anchors(self) -> List[Dict[str, Any]]:
        anchors: List[Dict[str, Any]] = []
        data = self.image_data

        if not data:
            self.container_anchors = anchors
            return anchors

        if not self.large_image_mode:
            anchors = self._scan_box_region(data, base_offset=0)
        else:
            head = data[: self.HEAD_TAIL_SCAN_BYTES]
            tail_start = max(0, self.image_size - self.HEAD_TAIL_SCAN_BYTES)
            tail = data[tail_start:]

            anchors.extend(self._scan_box_region(head, base_offset=0))
            anchors.extend(self._scan_box_region(tail, base_offset=tail_start))

            seen = set()
            deduped = []
            for a in anchors:
                key = (a["type"], a["offset"], a["size"])
                if key not in seen:
                    seen.add(key)
                    deduped.append(a)
            anchors = deduped

        anchors.sort(key=lambda x: x["offset"])
        self.container_anchors = anchors
        return anchors

    def has_reliable_container(self) -> bool:
        for anchor in self.container_anchors:
            if anchor["type"] != "moov" or anchor.get("size", 0) <= 0:
                continue

            moov_start = anchor["offset"]
            moov_end = min(self.image_size, moov_start + anchor["size"])

            if not self.image_data or moov_start >= len(self.image_data):
                continue

            window = self.image_data[moov_start:moov_end]
            if b"stco" in window or b"co64" in window:
                return True
        return False

    # ------------------------------------------------------------------
    # 2. Dual-mode candidate scanning
    # ------------------------------------------------------------------

    def dual_scan(
        self,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False,
    ) -> List[Dict[str, Any]]:
        self.candidates = self.dd_scanner.scan_candidates(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr,
        )
        self.scan_mode = getattr(self.dd_scanner, "scan_mode", "unknown")
        return self.candidates

    # ------------------------------------------------------------------
    # 3. Candidate scoring
    # ------------------------------------------------------------------

    @staticmethod
    def score_candidate(candidate: Dict[str, Any]) -> float:
        score = 0.0
        if candidate.get("contains_sps"):
            score += 4.0
        if candidate.get("contains_pps"):
            score += 2.5
        if candidate.get("contains_idr"):
            score += 4.0

        nal_count = candidate.get("nal_count", 0)
        size = candidate.get("size", 0)

        score += min(nal_count * 0.5, 6.0)
        score += min(size / 100000.0, 6.0)
        return score

    def group_by_proximity(
        self,
        candidates: List[Dict[str, Any]],
        max_gap: int = 1024 * 1024,
    ) -> List[List[Dict[str, Any]]]:
        if not candidates:
            return []

        sorted_cands = sorted(candidates, key=lambda c: c["start_offset"])
        groups: List[List[Dict[str, Any]]] = []
        current_group: List[Dict[str, Any]] = [sorted_cands[0]]

        for prev, curr in zip(sorted_cands, sorted_cands[1:]):
            gap = curr["start_offset"] - prev["end_offset"]
            if gap <= max_gap:
                current_group.append(curr)
            else:
                groups.append(current_group)
                current_group = [curr]

        groups.append(current_group)
        return groups

    @staticmethod
    def group_score(group: List[Dict[str, Any]]) -> float:
        if not group:
            return 0.0

        total_size = sum(c.get("size", 0) for c in group)
        total_nals = sum(c.get("nal_count", 0) for c in group)

        has_sps = any(c.get("contains_sps") for c in group)
        has_pps = any(c.get("contains_pps") for c in group)
        has_idr = any(c.get("contains_idr") for c in group)

        score = 0.0
        if has_sps:
            score += 5.0
        if has_pps:
            score += 2.0
        if has_idr:
            score += 5.0

        score += min(total_size / 200000.0, 20.0)
        score += min(total_nals * 0.4, 12.0)
        return score

    def _estimate_keep_top_k(self, keep_top_k: Optional[int]) -> Optional[int]:
        if keep_top_k is not None:
            return keep_top_k
        return 12 if self.large_image_mode else 5

    def _select_candidates_within_mdat(self) -> List[Dict[str, Any]]:
        mdat_ranges = [
            (a["offset"], a["offset"] + a["size"])
            for a in self.container_anchors
            if a["type"] == "mdat"
        ]

        if not mdat_ranges:
            return []

        selected = []
        for cand in self.candidates:
            cstart = cand["start_offset"]
            cend = cand["end_offset"]
            for mstart, mend in mdat_ranges:
                if cend > mstart and cstart < mend:
                    selected.append(cand)
                    break

        return selected

    # ------------------------------------------------------------------
    # 4. Evidence fusion
    # ------------------------------------------------------------------

    def fuse_evidence(
        self,
        keep_top_k: Optional[int] = None,
        mode: str = "auto",
        merge_gap: int = 1024,
        target_fragment_count: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        if not self.candidates:
            self.selected_fragments = []
            return []

        keep_top_k = self._estimate_keep_top_k(keep_top_k)

        if mode == "auto":
            mode = "cross_validate" if self.has_reliable_container() else "nal_driven"

        selected_candidates: List[Dict[str, Any]] = []

        if mode == "container_driven":
            selected_candidates = self._select_candidates_within_mdat()
            if not selected_candidates:
                selected_candidates = list(self.candidates)

            selected_candidates.sort(
                key=lambda c: (self.score_candidate(c), c.get("size", 0)),
                reverse=True,
            )

        elif mode == "nal_driven":
            filtered = [c for c in self.candidates if c.get("contains_sps") or c.get("contains_idr")]
            if not filtered:
                filtered = list(self.candidates)

            groups = self.group_by_proximity(filtered)
            ranked_groups = sorted(groups, key=self.group_score, reverse=True)

            selected_group_count = 1 if ranked_groups else 0
            if self.large_image_mode:
                selected_group_count = min(3, len(ranked_groups))

            for group in ranked_groups[:selected_group_count]:
                group = sorted(group, key=lambda c: c["start_offset"])
                selected_candidates.extend(group)

            if not selected_candidates:
                selected_candidates = list(self.candidates)

        elif mode == "cross_validate":
            selected_candidates = self._select_candidates_within_mdat()
            if not selected_candidates:
                selected_candidates = list(self.candidates)

            selected_candidates.sort(
                key=lambda c: (
                    int(bool(c.get("contains_sps"))) + int(bool(c.get("contains_idr"))),
                    c.get("nal_count", 0),
                    c.get("size", 0),
                ),
                reverse=True,
            )
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")

        if not selected_candidates:
            self.selected_fragments = []
            return []

        MIN_FRAGMENT_SIZE = 128

        intervals = [
            (c["start_offset"], c["end_offset"])
            for c in selected_candidates
            if (c["end_offset"] - c["start_offset"]) >= MIN_FRAGMENT_SIZE
        ]

        merged = sorted(intervals, key=lambda x: x[0])

        if keep_top_k is not None and len(merged) > keep_top_k:
            merged = merged[:keep_top_k]

        self.selected_fragments = merged
        return merged

    # ------------------------------------------------------------------
    # 5. Full scanner pipeline
    # ------------------------------------------------------------------

    def scan_and_select(
        self,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False,
        keep_top_k: Optional[int] = None,
        fusion_mode: str = "auto",
        merge_gap: int = 1024,
        target_fragment_count: Optional[int] = None,
        prefer_mapping: bool = True,
        mapping_order: str = "original_order",
        include_metadata_fragments: bool = False,
    ) -> Dict[str, Any]:
        """
        Full scanner pipeline.

        prefer_mapping:
        - True: if mapping.json exists and contains pool_start/pool_end,
                return true fragment boundaries from mapping first.
        - False: ignore mapping and use DDScanner + fusion logic only.

        mapping_order:
        - "original_order": returns true logical fragment order
        - "shuffled_order": returns physical .dd order
        """
        self.selected_fragment_records = []
        self.scan_container_anchors()

        # Ground-truth / experiment mode
        if prefer_mapping:
            #mapped = self._load_fragments_from_mapping(order_by=mapping_order, include_metadata=False)
            #include_metadata = "mode_b" in self.image_path.lower()
            mapped = self._load_fragments_from_mapping(
                order_by=mapping_order,
                include_metadata=include_metadata_fragments,
            )
            if mapped:
                self.scan_mode = "mapping_json"
                self.candidates = []
                self.selected_fragments = mapped
                return {
                    "image_path": self.image_path,
                    "image_size": self.image_size,
                    "large_image_mode": self.large_image_mode,
                    "scan_mode": self.scan_mode,
                    "container_anchor_count": len(self.container_anchors),
                    "candidate_count": 0,
                    "selected_fragment_count": len(self.selected_fragments),
                    "selected_fragments": self.selected_fragments,
                    "fusion_mode": "mapping_json",
                    "effective_keep_top_k": None,
                    "target_fragment_count": target_fragment_count,
                    "mapping_order": mapping_order,
                    "include_metadata_fragments": include_metadata_fragments,
                }

        # Auto mode
        self.dual_scan(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr,
        )
        self.fuse_evidence(
            keep_top_k=keep_top_k,
            mode=fusion_mode,
            merge_gap=merge_gap,
            target_fragment_count=target_fragment_count,
        )

        return {
            "image_path": self.image_path,
            "image_size": self.image_size,
            "large_image_mode": self.large_image_mode,
            "scan_mode": self.scan_mode,
            "container_anchor_count": len(self.container_anchors),
            "candidate_count": len(self.candidates),
            "selected_fragment_count": len(self.selected_fragments),
            "selected_fragments": self.selected_fragments,
            "fusion_mode": fusion_mode,
            "effective_keep_top_k": self._estimate_keep_top_k(keep_top_k),
            "target_fragment_count": target_fragment_count,
            "mapping_order": None,
            "include_metadata_fragments": False,
        }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python scanner.py <image.dd>")
        sys.exit(1)

    image_path = sys.argv[1]
    scanner = FragmentScanner(image_path)
    #result = scanner.scan_and_select()
    result = scanner.scan_and_select(include_metadata_fragments=True)
    print(json.dumps(result, indent=2))
    print("\n[DEBUG] selected_fragment_records:")
    print(json.dumps(scanner.selected_fragment_records, indent=2))
    print("\n[DEBUG] container_anchors:")
    print(json.dumps(scanner.container_anchors, indent=2))
    print(json.dumps(result, indent=2))
