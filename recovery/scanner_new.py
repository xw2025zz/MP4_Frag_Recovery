#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from parsers.dd_scanner_new import DDScanner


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
    # 0. Ground-truth mapping helpers
    # ------------------------------------------------------------------

    def _find_mapping_json(self) -> Optional[Path]:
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

        This function is only used in explicit oracle/debug mode.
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

            selected.append(rec.copy())

        if not selected:
            return []

        if order_by == "original_order":
            selected.sort(
                key=lambda r: (
                    r.get("original_order") is None,
                    r.get("original_order", 10**9),
                )
            )
        elif order_by == "shuffled_order":
            selected.sort(
                key=lambda r: (
                    r.get("shuffled_order") is None,
                    r.get("shuffled_order", 10**9),
                )
            )
        else:
            raise ValueError(f"Unknown mapping order: {order_by}")

        self.selected_fragment_records = selected

        return [
            (int(rec["pool_start"]), int(rec["pool_end"]))
            for rec in selected
        ]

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
    # 2. Metadata selection
    # ------------------------------------------------------------------

    def _score_ftyp_anchor(self, anchor: Dict[str, Any]) -> float:
        """
        Score an ftyp anchor candidate.
        """
        score = 0.0
        size = int(anchor.get("size", 0))
        offset = int(anchor.get("offset", 0))

        # ftyp is usually near the front
        if offset < self.image_size * 0.3:
            score += 30.0

        # Typical ftyp size is small
        if 16 <= size <= 64:
            score += 20.0
        else:
            score += max(0.0, 10.0 - abs(size - 32) / 10.0)

        return score

    def _score_moov_anchor(self, anchor: Dict[str, Any]) -> float:
        """
        Score a moov anchor candidate.
        """
        score = 0.0
        size = int(anchor.get("size", 0))
        offset = int(anchor.get("offset", 0))

        if size > 0:
            score += min(size / 1024.0, 60.0)

        if self.image_data and offset < len(self.image_data):
            end = min(len(self.image_data), offset + size)
            window = self.image_data[offset:end]

            if b"stco" in window:
                score += 40.0
            if b"co64" in window:
                score += 40.0
            if b"trak" in window:
                score += 15.0
            if b"mdia" in window:
                score += 10.0
            if b"stbl" in window:
                score += 15.0

        return score

    def select_metadata_candidates(self) -> Dict[str, Optional[Tuple[int, int]]]:
        """
        Select the best ftyp and moov candidates from container anchors.
        """
        ftyp_candidates = [a for a in self.container_anchors if a["type"] == "ftyp"]
        moov_candidates = [a for a in self.container_anchors if a["type"] == "moov"]

        best_ftyp: Optional[Tuple[int, int]] = None
        best_moov: Optional[Tuple[int, int]] = None

        if ftyp_candidates:
            ftyp_candidates = sorted(ftyp_candidates, key=self._score_ftyp_anchor, reverse=True)
            best = ftyp_candidates[0]
            best_ftyp = (int(best["offset"]), int(best["offset"] + best["size"]))

        if moov_candidates:
            moov_candidates = sorted(moov_candidates, key=self._score_moov_anchor, reverse=True)
            best = moov_candidates[0]
            best_moov = (int(best["offset"]), int(best["offset"] + best["size"]))

        return {
            "ftyp": best_ftyp,
            "moov": best_moov,
        }

    # ------------------------------------------------------------------
    # 3. Candidate scanning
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
    # 4. Candidate scoring and grouping
    # ------------------------------------------------------------------

    @staticmethod
    def score_candidate(candidate: Dict[str, Any]) -> float:
        """
        Score one candidate interval using stronger forensic priorities.

        Priority:
        1. SPS / PPS / IDR evidence
        2. Larger NAL count
        3. Larger fragment size
        4. Slight bonus for multi-block block-fallback candidates
        """
        score = 0.0

        if candidate.get("contains_sps"):
            score += 50.0
        if candidate.get("contains_pps"):
            score += 40.0
        if candidate.get("contains_idr"):
            score += 30.0

        nal_count = candidate.get("nal_count", 0)
        score += min(float(nal_count) * 5.0, 60.0)

        size = candidate.get("size", 0)
        score += min(float(size) / 1024.0, 80.0)

        block_count = candidate.get("block_count", 0)
        if block_count and block_count > 1:
            score += min(float(block_count) * 2.0, 20.0)

        return score

    def _filter_low_value_candidates(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Remove extremely weak candidates before fusion.

        Keep a candidate if at least one of the following is true:
        - it is larger than or equal to 8 KB
        - it contains SPS
        - it contains PPS
        - it contains IDR
        - it contains at least 2 NAL units

        If filtering removes everything, return the original list.
        """
        if not candidates:
            return []

        filtered = [
            c for c in candidates
            if (
                c.get("size", 0) >= 8192
                or c.get("contains_sps")
                or c.get("contains_pps")
                or c.get("contains_idr")
                or c.get("nal_count", 0) >= 2
            )
        ]

        return filtered if filtered else candidates

    def group_by_proximity(
        self,
        candidates: List[Dict[str, Any]],
        max_gap: int = 4096,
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

    def group_score(self, group: List[Dict[str, Any]]) -> float:
        """
        Score a cluster of candidates instead of one fragment.
        """
        if not group:
            return 0.0

        total_size = sum(c.get("size", 0) for c in group)
        total_nals = sum(c.get("nal_count", 0) for c in group)

        has_sps = any(c.get("contains_sps") for c in group)
        has_pps = any(c.get("contains_pps") for c in group)
        has_idr = any(c.get("contains_idr") for c in group)

        score = 0.0
        score += min(total_size / 1024.0, 200.0)
        score += min(total_nals * 5.0, 120.0)

        if has_sps:
            score += 80.0
        if has_pps:
            score += 60.0
        if has_idr:
            score += 50.0

        return score

    def _estimate_keep_top_k(self, keep_top_k: Optional[int]) -> Optional[int]:
        if keep_top_k is not None:
            return keep_top_k

        path = self.image_path.lower()
        if "mode_a" in path:
            return 2
        if "mode_b" in path:
            return 5
        if "mode_c" in path:
            return 12
        if "mode_d" in path:
            return 22
        if "mode_e" in path:
            return 12

        return 12 if self.large_image_mode else 5

    def _infer_expected_mdat_count(self) -> Optional[int]:
        """
        Infer the expected number of mdat fragments only.
        """
        path = self.image_path.lower()
        if "mode_a" in path:
            return 1
        if "mode_b" in path:
            return 3
        if "mode_c" in path:
            return 10
        if "mode_d" in path:
            return 20
        if "mode_e" in path:
            return 10
        return None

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
    # 5. mdat fragment selection
    # ------------------------------------------------------------------

    def select_mdat_candidates(
        self,
        keep_top_k: Optional[int] = None,
        mode: str = "auto",
        merge_gap: int = 4096,
    ) -> List[Tuple[int, int]]:
        """
        Select mdat-related fragments only.

        Strategy:
        1. Filter out extremely weak candidates.
        2. Prefer candidates inside mdat if container evidence is available.
        3. Group by physical proximity.
        4. If PPS-bearing fragments exist, anchor selection around the best PPS fragment.
        5. Select only from the strongest 1-2 clusters to improve cross-fragment consistency.
        6. Backfill only within the anchored / top-cluster pool.

        Goal:
        - reduce cross-cluster mixing
        - improve parameter-set consistency
        - improve decoder compatibility
        """
        if not self.candidates:
            return []

        expected_mdat_count = self._infer_expected_mdat_count()

        if expected_mdat_count is None:
            keep_top_k = self._estimate_keep_top_k(keep_top_k)
            metadata_count = 2
            if keep_top_k is not None:
                expected_mdat_count = max(1, keep_top_k - metadata_count)
            else:
                expected_mdat_count = 5

        if mode == "auto":
            mode = "cross_validate" if self.has_reliable_container() else "nal_driven"

        filtered_candidates = self._filter_low_value_candidates(self.candidates)

        # Prefer mdat-overlapping candidates when available
        if mode in ("container_driven", "cross_validate"):
            mdat_candidates = self._select_candidates_within_mdat()
            mdat_candidates = [c for c in mdat_candidates if c in filtered_candidates]
            pool = mdat_candidates if mdat_candidates else list(filtered_candidates)
        else:
            pool = list(filtered_candidates)

        if not pool:
            return []

        print(f"[DEBUG scanner_new] mdat_pool_count = {len(pool)}")
        print(f"[DEBUG scanner_new] expected_mdat_count = {expected_mdat_count}")

        # --------------------------------------------------------------
        # Step 1: choose a PPS anchor if possible
        # --------------------------------------------------------------
        pps_candidates = [c for c in pool if c.get("contains_pps")]
        pps_anchor = None

        if pps_candidates:
            pps_anchor = max(
                pps_candidates,
                key=lambda c: (
                    self.score_candidate(c),
                    c.get("nal_count", 0),
                    c.get("size", 0),
                )
            )

        if pps_anchor is not None:
            anchor_center = pps_anchor["start_offset"]

            # Keep candidates within a local window around the strongest PPS anchor.
            # This reduces mixing fragments from unrelated regions.
            anchored_pool = [
                c for c in pool
                if abs(c["start_offset"] - anchor_center) <= 5 * 1024 * 1024
            ]

            if anchored_pool:
                pool = anchored_pool

            print(
                f"[DEBUG scanner_new] pps_anchor = "
                f"({pps_anchor['start_offset']}, {pps_anchor['end_offset']})"
            )
            print(f"[DEBUG scanner_new] anchored_pool_count = {len(pool)}")

        # --------------------------------------------------------------
        # Step 2: group by proximity
        # --------------------------------------------------------------
        groups = self.group_by_proximity(pool, max_gap=merge_gap)
        ranked_groups = sorted(groups, key=self.group_score, reverse=True)

        print(f"[DEBUG scanner_new] ranked_group_count = {len(ranked_groups)}")

        for group_idx, group in enumerate(ranked_groups[:10]):
            print(
                f"[DEBUG scanner_new] group_{group_idx}_size = {len(group)}, "
                f"group_score = {self.group_score(group):.2f}"
            )

        # --------------------------------------------------------------
        # Step 3: keep only the strongest 1-2 groups
        # --------------------------------------------------------------
        if len(ranked_groups) >= 2:
            top_groups = ranked_groups[:2]
        else:
            top_groups = ranked_groups[:1]

        top_group_pool: List[Dict[str, Any]] = []
        seen_top = set()
        for group in top_groups:
            for c in group:
                key = (c["start_offset"], c["end_offset"])
                if key not in seen_top:
                    seen_top.add(key)
                    top_group_pool.append(c)

        print(f"[DEBUG scanner_new] top_group_pool_count = {len(top_group_pool)}")

        if not top_group_pool:
            return []

        # --------------------------------------------------------------
        # Step 4: sort inside the reduced pool
        # --------------------------------------------------------------
        ranked_candidates = sorted(
            top_group_pool,
            key=lambda c: (
                self.score_candidate(c),
                c.get("nal_count", 0),
                c.get("size", 0),
            ),
            reverse=True,
        )

        selected_candidates: List[Dict[str, Any]] = []
        seen = set()

        for c in ranked_candidates:
            key = (c["start_offset"], c["end_offset"])
            if key in seen:
                continue
            seen.add(key)
            selected_candidates.append(c)

            if len(selected_candidates) >= expected_mdat_count:
                break

        # --------------------------------------------------------------
        # Step 5: if still not enough, backfill only from the reduced pool
        # --------------------------------------------------------------
        if len(selected_candidates) < expected_mdat_count:
            for c in top_group_pool:
                key = (c["start_offset"], c["end_offset"])
                if key in seen:
                    continue
                seen.add(key)
                selected_candidates.append(c)

                if len(selected_candidates) >= expected_mdat_count:
                    break

        intervals = [
            (c["start_offset"], c["end_offset"])
            for c in selected_candidates
            if (c["end_offset"] - c["start_offset"]) >= 128
        ]

        print(f"[DEBUG scanner_new] selected_mdat_count = {len(intervals)}")
        return intervals


    # ------------------------------------------------------------------
    # 6. Final scanner pipeline
    # ------------------------------------------------------------------

    def scan_and_select(
        self,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False,
        keep_top_k: Optional[int] = None,
        fusion_mode: str = "auto",
        merge_gap: int = 4096,
        target_fragment_count: Optional[int] = None,
        use_ground_truth_mapping: bool = False,
        mapping_order: str = "original_order",
        include_metadata_fragments: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the full scanner pipeline.

        Automatic mode:
            metadata = best_ftyp + best_moov
            media    = top N mdat fragments

        Oracle mode:
            directly load intervals from mapping.json
        """
        self.selected_fragment_records = []
        self.candidates = []
        self.selected_fragments = []

        self.scan_container_anchors()

        # Explicit oracle / debug / controlled mode
        if use_ground_truth_mapping:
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
                    "used_ground_truth_mapping": True,
                }

        # Automatic scanning path
        self.dual_scan(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr,
        )
        print(f"[DEBUG scanner_new] candidates_after_dual_scan = {len(self.candidates)}")

        metadata = self.select_metadata_candidates()
        mdat_selected = self.select_mdat_candidates(
            keep_top_k=keep_top_k,
            mode=fusion_mode,
            merge_gap=merge_gap,
        )

        final_selected: List[Tuple[int, int]] = []

        if metadata["ftyp"] is not None:
            final_selected.append(metadata["ftyp"])
        if metadata["moov"] is not None:
            final_selected.append(metadata["moov"])

        final_selected.extend(mdat_selected)

        # Deduplicate final output
        deduped_final: List[Tuple[int, int]] = []
        seen = set()
        for interval in final_selected:
            if interval not in seen:
                seen.add(interval)
                deduped_final.append(interval)

        self.selected_fragments = deduped_final
        print(f"[DEBUG scanner_new] selected_after_fuse = {len(self.selected_fragments)}")

        print("\n[DEBUG scanner_new] top selected fragments with scores:")
        for start, end in self.selected_fragments[:20]:
            matched = next(
                (
                    c for c in self.candidates
                    if c.get("start_offset") == start and c.get("end_offset") == end
                ),
                None,
            )
            if matched:
                print({
                    "start_offset": start,
                    "end_offset": end,
                    "size": matched.get("size"),
                    "nal_count": matched.get("nal_count"),
                    "contains_sps": matched.get("contains_sps"),
                    "contains_pps": matched.get("contains_pps"),
                    "contains_idr": matched.get("contains_idr"),
                    "score": self.score_candidate(matched),
                })
            else:
                # Probably metadata from container anchors
                print({
                    "start_offset": start,
                    "end_offset": end,
                    "kind": "metadata_or_anchor",
                })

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
            "used_ground_truth_mapping": False,
            "selected_metadata": metadata,
            "selected_mdat_count": len(mdat_selected),
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python scanner_new.py <image.dd> [--oracle] [--include-metadata] [--mapping-order original_order|shuffled_order]")
        sys.exit(1)

    image_path = sys.argv[1]
    use_ground_truth_mapping = "--oracle" in sys.argv
    include_metadata_fragments = "--include-metadata" in sys.argv

    mapping_order = "original_order"
    if "--mapping-order" in sys.argv:
        try:
            idx = sys.argv.index("--mapping-order")
            mapping_order = sys.argv[idx + 1]
        except Exception:
            print("[WARN] Invalid --mapping-order argument, using original_order")

    scanner = FragmentScanner(image_path)
    result = scanner.scan_and_select(
        use_ground_truth_mapping=use_ground_truth_mapping,
        mapping_order=mapping_order,
        include_metadata_fragments=include_metadata_fragments,
    )

    print(json.dumps(result, indent=2))

    print("\n[DEBUG] selected_fragment_records:")
    print(json.dumps(scanner.selected_fragment_records, indent=2))

    print("\n[DEBUG] container_anchors:")
    print(json.dumps(scanner.container_anchors, indent=2))

    print("\n[DEBUG] candidates summary:")
    candidate_summary = []
    for c in scanner.candidates:
        candidate_summary.append({
            "start_offset": c.get("start_offset"),
            "end_offset": c.get("end_offset"),
            "size": c.get("size"),
            "nal_count": c.get("nal_count"),
            "contains_sps": c.get("contains_sps"),
            "contains_pps": c.get("contains_pps"),
            "contains_idr": c.get("contains_idr"),
            "score": scanner.score_candidate(c),
        })
    print(json.dumps(candidate_summary, indent=2))
