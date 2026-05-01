#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import heapq
import os
import struct
import subprocess
import zlib
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple


# ----------------------------------------------------------------------
# H.264 utilities
# ----------------------------------------------------------------------

@dataclass
class NALUnit:
    data: bytes
    offset: int = 0

    @property
    def nal_type(self) -> int:
        if not self.data:
            return -1
        return self.data[0] & 0x1F

    def is_idr(self) -> bool:
        return self.nal_type == 5

    def is_sps(self) -> bool:
        return self.nal_type == 7

    def is_pps(self) -> bool:
        return self.nal_type == 8

    def is_vcl(self) -> bool:
        return self.nal_type in (1, 2, 3, 4, 5)


def extract_nal_units_from_annexb(data: bytes) -> List[NALUnit]:
    """
    Extract NAL units from Annex-B formatted data.
    """
    nals: List[NALUnit] = []
    i = 0
    length = len(data)

    while i < length - 3:
        start_code_len = 0
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                start_code_len = 3
            elif i + 3 < length and data[i + 2] == 0 and data[i + 3] == 1:
                start_code_len = 4

        if start_code_len == 0:
            i += 1
            continue

        start = i + start_code_len
        j = start
        while j < length - 3:
            if data[j] == 0 and data[j + 1] == 0 and (
                data[j + 2] == 1 or (j + 3 < length and data[j + 2] == 0 and data[j + 3] == 1)
            ):
                break
            j += 1

        nal_data = data[start:j]
        if nal_data:
            nals.append(NALUnit(nal_data, offset=i))

        i = j

    return nals


# ----------------------------------------------------------------------
# Edge-weight helpers
# ----------------------------------------------------------------------

def ncd_similarity(a: bytes, b: bytes) -> float:
    if not a or not b:
        return 1.0

    try:
        compressed_ab = len(zlib.compress(a + b))
        compressed_a = len(zlib.compress(a))
        compressed_b = len(zlib.compress(b))
    except Exception:
        return 1.0

    if compressed_a == 0 or compressed_b == 0:
        return 1.0

    ncd_val = (compressed_ab - min(compressed_a, compressed_b)) / max(compressed_a, compressed_b)
    return min(max(ncd_val, 0.0), 1.0)


def mp4_box_continuity(prev_data: bytes, next_data: bytes) -> float:
    min_prev = min(8, len(prev_data))
    for overlap in range(1, min_prev + 1):
        candidate = prev_data[-overlap:] + next_data[: 8 - overlap] if overlap < 8 else prev_data[-8:]
        if len(candidate) < 8:
            continue
        try:
            box_size = struct.unpack(">I", candidate[:4])[0]
            box_type = candidate[4:8]
            if box_size > 0 and box_type in (b"ftyp", b"moov", b"mdat", b"trak", b"mdia", b"minf", b"stbl"):
                return 0.8
        except Exception:
            pass
    return 0.0


def h264_reference_constraint(prev_frag: bytes, next_frag: bytes) -> float:
    """
    Very coarse heuristic only for graph search.
    It does NOT attempt to model H.264 display order.
    """
    try:
        from parsers.avcc_converter import AVCCConverter

        prev_annexb = AVCCConverter(prev_frag).to_annexb(min_valid_nals=1) or prev_frag
        next_annexb = AVCCConverter(next_frag).to_annexb(min_valid_nals=1) or next_frag
    except Exception:
        prev_annexb = prev_frag
        next_annexb = next_frag

    nals_prev = extract_nal_units_from_annexb(prev_annexb)
    nals_next = extract_nal_units_from_annexb(next_annexb)

    has_vcl_next = any(nal.is_vcl() for nal in nals_next)
    if not has_vcl_next:
        return 1.0

    has_ref_prev = any((nal.is_idr() or nal.nal_type == 1) for nal in nals_prev if nal.is_vcl())
    return 1.0 if has_ref_prev else 0.0


def compute_edge_weight(
    frag_i_data: bytes,
    frag_j_data: bytes,
    weight_ncd: float = 0.4,
    weight_mp4: float = 0.3,
    weight_h264: float = 0.3,
) -> float:
    ncd_score = 1.0 - ncd_similarity(frag_i_data, frag_j_data)
    mp4_score = mp4_box_continuity(frag_i_data, frag_j_data)
    h264_score = h264_reference_constraint(frag_i_data, frag_j_data)

    return (
        weight_ncd * ncd_score +
        weight_mp4 * mp4_score +
        weight_h264 * h264_score
    )


# ----------------------------------------------------------------------
# Simple beam search
# ----------------------------------------------------------------------

class Path:
    __slots__ = ("nodes", "total_weight", "last_node")

    def __init__(self, nodes: List[int], total_weight: float):
        self.nodes = nodes
        self.total_weight = total_weight
        self.last_node = nodes[-1] if nodes else -1

    def __lt__(self, other: "Path") -> bool:
        return self.total_weight > other.total_weight


def beam_search(
    num_fragments: int,
    edge_weights: List[List[float]],
    beam_width: int = 64,
) -> List[int]:
    if num_fragments == 1:
        return [0]

    beam: List[Path] = []
    for i in range(num_fragments):
        heapq.heappush(beam, Path([i], 0.0))

    beam = heapq.nlargest(beam_width, beam, key=lambda p: p.total_weight)

    for _ in range(num_fragments):
        new_beam: List[Path] = []
        for path in beam:
            used = set(path.nodes)
            last = path.last_node

            expanded = False
            for nxt in range(num_fragments):
                if nxt in used:
                    continue
                expanded = True
                weight = path.total_weight + edge_weights[last][nxt]
                heapq.heappush(new_beam, Path(path.nodes + [nxt], weight))

            if not expanded:
                heapq.heappush(new_beam, path)

        new_beam = heapq.nlargest(beam_width, new_beam, key=lambda p: p.total_weight)
        if not new_beam:
            break
        beam = new_beam

    best = max(beam, key=lambda p: p.total_weight)
    return best.nodes


# ----------------------------------------------------------------------
# Main engine
# ----------------------------------------------------------------------

class ReassemblyEngine:
    """
    Reassembly engine with two modes:
    - linear mode: for large files / many fragments
    - graph mode: for smaller inputs

    Important strategy:
    - Keep original fragment order (linear or graph result) as decode-order candidate
    - Join RAW bytes first
    - Convert the WHOLE joined stream from AVCC to Annex-B once
    - Only fallback to per-fragment conversion if whole-stream conversion fails
    """

    LARGE_TOTAL_BYTES = 50 * 1024 * 1024
    MAX_GRAPH_FRAGMENTS = 10
    MIN_FRAGMENT_SIZE = 1024

    def __init__(self, image_path: str, scan_mode: str = "unknown"):
        self.image_path = image_path
        self.scan_mode = scan_mode
        self._frag_data_cache: Dict[Tuple[int, int], bytes] = {}

    # ------------------------------------------------------------------
    # Basic file IO
    # ------------------------------------------------------------------

    def _get_fragment_data(self, start: int, end: int) -> bytes:
        key = (start, end)
        if key in self._frag_data_cache:
            return self._frag_data_cache[key]

        if end <= start:
            self._frag_data_cache[key] = b""
            return b""

        with open(self.image_path, "rb") as f:
            f.seek(start)
            data = f.read(end - start)

        self._frag_data_cache[key] = data
        return data

    @staticmethod
    def _derive_mp4_path(output_h264: str) -> str:
        if "." in output_h264:
            return output_h264.rsplit(".", 1)[0] + ".mp4"
        return output_h264 + ".mp4"

    # ------------------------------------------------------------------
    # Mode B mapping/container rebuild
    # ------------------------------------------------------------------

    def rebuild_mode_b_from_records(
        self,
        fragment_records: List[Dict[str, Any]],
        output_mp4: str,
        expected_layout: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Mode B container-level rebuild using mapping_json records.

        This bypasses H.264 reconstruction and directly reassembles
        MP4 container based on pool offsets and original_order.
        """
        if not fragment_records:
            return {
                "success": False,
                "error": "No fragment records provided",
                "output_mp4": output_mp4,
            }

        # 1. filter valid fragments (drop noise)
        fragments: List[Dict[str, Any]] = []
        for frag in fragment_records:
            if frag.get("is_noise", False):
                continue

            if frag.get("pool_start") is None or frag.get("pool_end") is None:
                continue

            if frag.get("original_order") is None:
                continue

            fragments.append(frag)

        if not fragments:
            return {
                "success": False,
                "error": "No valid Mode B fragments after filtering",
                "output_mp4": output_mp4,
            }

        # 2. sort by original order
        fragments = sorted(fragments, key=lambda x: x["original_order"])

        # 3. detect layout
        by_name = {f.get("fragment_id", ""): f for f in fragments}
        layout = "unknown"
        if {"ftyp.bin", "mdat.bin", "moov.bin"} <= set(by_name):
            ftyp_o = by_name["ftyp.bin"]["original_order"]
            mdat_o = by_name["mdat.bin"]["original_order"]
            moov_o = by_name["moov.bin"]["original_order"]

            if ftyp_o < moov_o < mdat_o:
                layout = "front_moov"
            elif ftyp_o < mdat_o < moov_o:
                layout = "back_moov"

        if expected_layout and layout != "unknown" and layout != expected_layout:
            return {
                "success": False,
                "error": f"Layout mismatch: expected {expected_layout}, got {layout}",
                "output_mp4": output_mp4,
                "layout": layout,
            }

        # 4. source continuity check
        warnings: List[str] = []
        for i in range(len(fragments) - 1):
            cur = fragments[i]
            nxt = fragments[i + 1]

            cur_end = cur.get("source_end")
            nxt_start = nxt.get("source_start")

            if cur_end is None or nxt_start is None:
                continue

            if int(nxt_start) != int(cur_end) + 1:
                warnings.append(
                    f"gap/overlap between {cur.get('fragment_id')} ({cur_end}) "
                    f"and {nxt.get('fragment_id')} ({nxt_start})"
                )

        # 5. rebuild by pool offsets
        rebuilt = bytearray()
        ordered_summary: List[Dict[str, Any]] = []

        for frag in fragments:
            start = int(frag["pool_start"])
            end = int(frag["pool_end"])

            data = self._get_fragment_data(start, end)
            rebuilt.extend(data)

            ordered_summary.append({
                "fragment_id": frag.get("fragment_id"),
                "order": frag.get("original_order"),
                "pool": (start, end),
            })

        # 6. write MP4
        try:
            with open(output_mp4, "wb") as f:
                f.write(bytes(rebuilt))
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to write MP4: {e}",
                "output_mp4": output_mp4,
            }

        # 7. result
        return {
            "success": True,
            "mode": "mode_b_mapping",
            "output_mp4": output_mp4,
            "layout": layout,
            "fragment_count": len(fragments),
            "ordered_fragments": ordered_summary,
            "output_size": len(rebuilt),
            "source_warnings": warnings,
            "build_strategy": "mapping_json_container_rebuild",
            "h264_ok": None,
            "mp4_ok": True,
        }

    # ------------------------------------------------------------------
    # Direct MP4 bypass
    # ------------------------------------------------------------------

    @staticmethod
    def _looks_like_full_mp4(data: bytes) -> bool:
        if len(data) < 32:
            return False

        head = data[:64]
        if b"ftyp" not in head:
            return False

        if b"moov" not in data:
            return False

        if b"mdat" not in data:
            return False

        return True

    def _try_direct_mp4_bypass(
        self,
        fragments: List[Tuple[int, int]],
        output_mp4: Optional[str],
        output_h264: str,
    ) -> Optional[Dict[str, Any]]:
        """
        If the selected data is already a complete MP4 container,
        write it directly and bypass H.264 reconstruction.
        """
        if len(fragments) != 1:
            return None

        start, end = fragments[0]
        data = self._get_fragment_data(start, end)

        if not self._looks_like_full_mp4(data):
            return None

        target_mp4 = output_mp4 or self._derive_mp4_path(output_h264)

        try:
            with open(target_mp4, "wb") as f:
                f.write(data)
        except Exception as e:
            return {
                "success": False,
                "mode": "direct_mp4_bypass",
                "error": f"Direct MP4 write failed: {e}",
                "output_h264": output_h264,
                "output_mp4": target_mp4,
                "h264_ok": None,
                "mp4_ok": False,
            }

        return {
            "success": True,
            "mode": "direct_mp4_bypass",
            "fragment_order": fragments,
            "fragment_count": 1,
            "output_h264": output_h264,
            "output_mp4": target_mp4,
            "used_parameter_sets": False,
            "used_fragment_fallback_for_parameter_sets": False,
            "build_strategy": "direct_full_mp4_copy",
            "h264_ok": None,
            "mp4_ok": True,
        }

    # ------------------------------------------------------------------
    # Parameter set extraction
    # ------------------------------------------------------------------

    def extract_annexb_parameter_sets(self) -> bytes:
        """
        Try extracting SPS/PPS from avcC in the original file context.
        For very large files, fragment fallback is usually cheaper and safer.
        """
        try:
            from parsers.avcc_parser import AVCCParser

            file_size = os.path.getsize(self.image_path)
            if file_size > 64 * 1024 * 1024:
                return b""

            with open(self.image_path, "rb") as f:
                image_data = f.read()

            parser = AVCCParser(image_data)
            if parser.parse():
                return parser.to_annexb()
        except Exception:
            pass

        return b""

    def extract_sps_pps_from_fragments(
        self,
        fragments: List[Tuple[int, int]],
    ) -> bytes:
        if not fragments:
            return b""

        sps_list: List[bytes] = []
        pps_list: List[bytes] = []

        for start, end in fragments:
            data = self._get_fragment_data(start, end)
            converted = self.convert_fragment_to_annexb(data)
            nals = extract_nal_units_from_annexb(converted)

            for nal in nals:
                if nal.is_sps():
                    if nal.data not in sps_list:
                        sps_list.append(nal.data)
                elif nal.is_pps():
                    if nal.data not in pps_list:
                        pps_list.append(nal.data)

            if sps_list and pps_list:
                break

        annexb = b""
        for sps in sps_list:
            annexb += b"\x00\x00\x00\x01" + sps
        for pps in pps_list:
            annexb += b"\x00\x00\x00\x01" + pps
        return annexb

    # ------------------------------------------------------------------
    # Fragment conversion
    # ------------------------------------------------------------------

    def convert_fragment_to_annexb(self, fragment_data: bytes) -> bytes:
        """
        Fallback helper only.
        Prefer convert_joined_raw_to_annexb() for actual rebuild.
        """
        try:
            from parsers.avcc_converter import AVCCConverter

            converter = AVCCConverter(fragment_data)
            annexb = converter.to_annexb(min_valid_nals=1)
            if annexb and len(annexb) > 0:
                return annexb
        except Exception:
            pass

        return fragment_data

    def convert_joined_raw_to_annexb(self, raw_joined: bytes) -> bytes:
        """
        Preferred path:
        Convert the whole joined raw stream once, preserving cross-fragment AVCC continuity.
        """
        if not raw_joined:
            return b""

        try:
            from parsers.avcc_converter import AVCCConverter

            converter = AVCCConverter(raw_joined)
            annexb = converter.to_annexb(min_valid_nals=2)
            if annexb and len(annexb) > 0:
                return annexb
        except Exception:
            pass

        return b""

    # ------------------------------------------------------------------
    # Mode decision
    # ------------------------------------------------------------------

    def should_use_simple_mode(self, fragments: List[Tuple[int, int]]) -> bool:
        if not fragments:
            return True

        total_bytes = sum(max(0, e - s) for s, e in fragments)
        if total_bytes >= self.LARGE_TOTAL_BYTES:
            return True

        if len(fragments) > self.MAX_GRAPH_FRAGMENTS:
            return True

        return False

    # ------------------------------------------------------------------
    # Stream construction
    # ------------------------------------------------------------------

    def _filter_fragments(self, fragments: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return [
            (s, e) for (s, e) in fragments
            if (e - s) >= self.MIN_FRAGMENT_SIZE
        ]

    def _join_raw_fragments(self, fragments: List[Tuple[int, int]]) -> bytes:
        """
        Join raw fragment bytes in the provided order.
        """
        buf = bytearray()
        for start, end in fragments:
            buf.extend(self._get_fragment_data(start, end))
        return bytes(buf)

    def _fallback_join_fragmentwise_annexb(self, fragments: List[Tuple[int, int]]) -> bytes:
        """
        Last-resort fallback if whole-stream AVCC conversion fails.
        """
        out = bytearray()
        for start, end in fragments:
            raw = self._get_fragment_data(start, end)
            converted = self.convert_fragment_to_annexb(raw)
            out.extend(converted)
        return bytes(out)

    def _build_h264_stream(
        self,
        fragments: List[Tuple[int, int]],
        param_sets: bytes,
    ) -> Tuple[bytes, str]:
        """
        Returns:
            (final_h264_bytes, strategy_name)
        """
        raw_joined = self._join_raw_fragments(fragments)

        annexb_joined = self.convert_joined_raw_to_annexb(raw_joined)
        if annexb_joined:
            out = bytearray()

            if param_sets:
                out.extend(param_sets)

            if param_sets:
                nals = extract_nal_units_from_annexb(annexb_joined)
                wrote_any = False
                for nal in nals:
                    if nal.is_sps() or nal.is_pps():
                        continue
                    out.extend(b"\x00\x00\x00\x01")
                    out.extend(nal.data)
                    wrote_any = True
                if wrote_any:
                    return bytes(out), "joined_raw_then_whole_avcc_filtered"

            if not out:
                out.extend(annexb_joined)
            else:
                out.extend(annexb_joined)
            return bytes(out), "joined_raw_then_whole_avcc_raw"

        fragmentwise = self._fallback_join_fragmentwise_annexb(fragments)
        if fragmentwise:
            out = bytearray()
            if param_sets:
                out.extend(param_sets)
            out.extend(fragmentwise)
            return bytes(out), "fragmentwise_fallback"

        raise RuntimeError("Failed to construct a valid Annex-B H.264 stream")

    # ------------------------------------------------------------------
    # Linear rebuild
    # ------------------------------------------------------------------

    def rebuild_linear(
        self,
        fragments: List[Tuple[int, int]],
        output_h264: str,
        output_mp4: Optional[str] = None,
        original_moov_layout: Optional[str] = None,
    ) -> Dict[str, Any]:
        fragments = sorted(fragments, key=lambda x: x[0])
        fragments = self._filter_fragments(fragments)

        if not fragments:
            return {
                "success": False,
                "mode": "linear",
                "error": "No usable fragments after filtering",
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "h264_ok": False,
                "mp4_ok": None,
            }

        param_sets = self.extract_annexb_parameter_sets()
        used_fallback = False

        if not param_sets:
            param_sets = self.extract_sps_pps_from_fragments(fragments)
            used_fallback = bool(param_sets)

        try:
            rebuilt_h264, build_strategy = self._build_h264_stream(
                fragments=fragments,
                param_sets=param_sets,
            )

            with open(output_h264, "wb") as out:
                out.write(rebuilt_h264)

            h264_ok = True
        except Exception as e:
            return {
                "success": False,
                "mode": "linear",
                "error": f"Writing H.264 failed: {e}",
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "h264_ok": False,
                "mp4_ok": None,
            }

        mp4_ok: Optional[bool] = None
        if h264_ok and output_mp4:
            mp4_ok = self.wrap_to_mp4(output_h264, output_mp4, original_moov_layout=original_moov_layout,)

        success = h264_ok if output_mp4 is None else (h264_ok and bool(mp4_ok))

        return {
            "success": success,
            "mode": "linear",
            "fragment_order": fragments,
            "fragment_count": len(fragments),
            "output_h264": output_h264,
            "output_mp4": output_mp4,
            "used_parameter_sets": bool(param_sets),
            "used_fragment_fallback_for_parameter_sets": used_fallback,
            "build_strategy": build_strategy,
            "h264_ok": h264_ok,
            "mp4_ok": mp4_ok,
        }

    # ------------------------------------------------------------------
    # Graph rebuild
    # ------------------------------------------------------------------

    def rebuild_graph(
        self,
        fragments: List[Tuple[int, int]],
        output_h264: str,
        output_mp4: Optional[str] = None,
        beam_width: int = 64,
        weight_ncd: float = 0.4,
        weight_mp4: float = 0.3,
        weight_h264: float = 0.3,
        original_moov_layout: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not fragments:
            return {"success": False, "mode": "graph", "error": "No fragments provided"}

        fragments = sorted(fragments, key=lambda x: x[0])
        n = len(fragments)
        frag_data = [self._get_fragment_data(s, e) for s, e in fragments]

        edge_weights = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                edge_weights[i][j] = compute_edge_weight(
                    frag_data[i],
                    frag_data[j],
                    weight_ncd=weight_ncd,
                    weight_mp4=weight_mp4,
                    weight_h264=weight_h264,
                )

        best_seq = beam_search(n, edge_weights, beam_width=beam_width)
        ordered_fragments = [fragments[i] for i in best_seq]
        ordered_fragments = self._filter_fragments(ordered_fragments)

        if not ordered_fragments:
            return {
                "success": False,
                "mode": "graph",
                "error": "No usable fragments after graph ordering and filtering",
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "h264_ok": False,
                "mp4_ok": None,
            }

        param_sets = self.extract_annexb_parameter_sets()
        used_fallback = False

        if not param_sets:
            param_sets = self.extract_sps_pps_from_fragments(ordered_fragments)
            used_fallback = bool(param_sets)

        try:
            rebuilt_h264, build_strategy = self._build_h264_stream(
                fragments=ordered_fragments,
                param_sets=param_sets,
            )

            with open(output_h264, "wb") as out:
                out.write(rebuilt_h264)

            h264_ok = True
        except Exception as e:
            return {
                "success": False,
                "mode": "graph",
                "error": f"Writing H.264 failed: {e}",
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "h264_ok": False,
                "mp4_ok": None,
            }

        mp4_ok: Optional[bool] = None
        if h264_ok and output_mp4:
            mp4_ok = self.wrap_to_mp4(output_h264, output_mp4, original_moov_layout=original_moov_layout,)

        success = h264_ok if output_mp4 is None else (h264_ok and bool(mp4_ok))

        return {
            "success": success,
            "mode": "graph",
            "fragment_order": ordered_fragments,
            "fragment_count": len(ordered_fragments),
            "beam_width": beam_width,
            "output_h264": output_h264,
            "output_mp4": output_mp4,
            "used_parameter_sets": bool(param_sets),
            "used_fragment_fallback_for_parameter_sets": used_fallback,
            "build_strategy": build_strategy,
            "h264_ok": h264_ok,
            "mp4_ok": mp4_ok,
        }

    # ------------------------------------------------------------------
    # Public rebuild entry
    # ------------------------------------------------------------------

    def rebuild(
        self,
        fragments: List[Tuple[int, int]],
        output_h264: str,
        output_mp4: Optional[str] = None,
        beam_width: int = 64,
        weight_ncd: float = 0.4,
        weight_mp4: float = 0.3,
        weight_h264: float = 0.3,
        original_moov_layout: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not fragments:
            return {"success": False, "error": "No fragments provided"}

        bypass_result = self._try_direct_mp4_bypass(
            fragments=fragments,
            output_mp4=output_mp4,
            output_h264=output_h264,
        )
        if bypass_result is not None:
            return bypass_result

        if self.should_use_simple_mode(fragments):
            return self.rebuild_linear(
                fragments=fragments,
                output_h264=output_h264,
                output_mp4=output_mp4,
                original_moov_layout=original_moov_layout,
            )

        return self.rebuild_graph(
            fragments=fragments,
            output_h264=output_h264,
            output_mp4=output_mp4,
            beam_width=beam_width,
            weight_ncd=weight_ncd,
            weight_mp4=weight_mp4,
            weight_h264=weight_h264,
            original_moov_layout=original_moov_layout,
        )

    # ------------------------------------------------------------------
    # MP4 wrapping
    # ------------------------------------------------------------------

    @staticmethod
    def wrap_to_mp4(h264_path: str, mp4_path: str, timeout: int = 300, original_moov_layout: Optional[str] = None,) -> bool:
        cmd = [
            "ffmpeg",
            "-y",
            "-fflags", "+genpts",
            "-analyzeduration", "100M",
            "-probesize", "100M",
            "-r", "30",
            "-i", h264_path,
            "-c:v", "copy",
            #"-movflags", "+faststart",
            #mp4_path,
        ]
        
        # Only force faststart when original file was front-moov
        if original_moov_layout == "front":
            cmd.extend(["-movflags", "+faststart"])

        cmd.append(mp4_path)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            stderr = result.stderr or ""

            if result.returncode == 0 and "non monotonically increasing dts" not in stderr.lower():
                return True

            print("[WARN] copy mux failed or DTS issue detected, retrying with re-encode...")
            print(stderr[-1500:])

            reencode_cmd = [
                "ffmpeg",
                "-y",
                "-fflags", "+genpts",
                "-analyzeduration", "100M",
                "-probesize", "100M",
                "-r", "30",
                "-i", h264_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                #"-movflags", "+faststart",
                #mp4_path,
            ]
            if original_moov_layout == "front":
                reencode_cmd.extend(["-movflags", "+faststart"])

            reencode_cmd.append(mp4_path)

            result2 = subprocess.run(
                reencode_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            if result2.returncode != 0:
                print("[ERROR] ffmpeg re-encode failed:")
                print((result2.stderr or "")[-2000:])
                return False

            return True

        except subprocess.TimeoutExpired:
            print(f"[ERROR] ffmpeg timed out after {timeout} seconds")
            return False
        except Exception as e:
            print(f"[ERROR] ffmpeg execution failed: {e}")
            return False
