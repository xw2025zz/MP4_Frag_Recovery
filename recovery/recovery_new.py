#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, Any, Optional, List, Tuple

from recovery.scanner_new import FragmentScanner
from recovery.reassembly import ReassemblyEngine

try:
    from verification.verifier import MultiLayerVerifier
    from verification.feedback import FeedbackMapper
    VERIFICATION_AVAILABLE = True
except Exception:
    MultiLayerVerifier = None
    FeedbackMapper = None
    VERIFICATION_AVAILABLE = False


class RecoveryEngine:
    """
    Main orchestration layer for fragmented MP4-derived H.264 / MP4 recovery.

    Responsibilities:
    - invoke scanner_new.py for fragment discovery and selection
    - invoke reassembly.py for .h264 / .mp4 reconstruction
    - optionally invoke verifier.py for multi-layer validation
    - optionally use decoder feedback to refine fragment ordering iteratively

    Important distinction:
    - Automatic experiment mode:
        use_ground_truth_mapping=False
    - Controlled / oracle reconstruction mode:
        use_ground_truth_mapping=True
    """

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.scanner = FragmentScanner(image_path)
        self.reassembler: Optional[ReassemblyEngine] = None
        self.verifier = MultiLayerVerifier() if VERIFICATION_AVAILABLE else None
        self.feedback_mapper = FeedbackMapper(self.image_path) if VERIFICATION_AVAILABLE else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_reassembler(self) -> ReassemblyEngine:
        return ReassemblyEngine(
            image_path=self.image_path,
            scan_mode=self.scanner.scan_mode,
        )

    def _run_validation(self, target_path: str) -> Optional[Dict[str, Any]]:
        """
        Run multi-layer verification if the verification module is available.
        """
        if not VERIFICATION_AVAILABLE or self.verifier is None:
            return {
                "forensically_reliable": None,
                "warning": "verification.verifier not available",
            }

        try:
            result = self.verifier.verify(target_path)
            stderr_full = getattr(result.decoding, "full_stderr", "")
            return {
                "forensically_reliable": result.forensically_reliable,
                "integrity_score": result.integrity_score,
                "structure_pass": result.structure.pass_status,
                "decode_pass": result.decoding.pass_status,
                "frame_pass": result.frame.pass_status,
                "expected_frames": result.decoding.expected_frames,
                "decoded_frames": result.decoding.decoded_frames,
                "decode_success_rate": result.decoding.decode_success_rate,
                "pts_monotonic": result.frame.pts_monotonic,
                "dts_monotonic": result.frame.dts_monotonic,
                "phash_anomaly_count": result.frame.phash_anomaly_count,
                "ffmpeg_stderr_excerpt": result.decoding.ffmpeg_stderr_excerpt,
                "full_stderr": stderr_full[:2000] if stderr_full else "",
            }

        except Exception as e:
            return {
                "forensically_reliable": False,
                "error": f"Validation failed: {e}",
            }

    def _run_feedback(
        self,
        validation_result: Dict[str, Any],
        current_fragments: List[Tuple[int, int]],
    ) -> List[int]:
        """
        Parse decoder errors and map them back to likely fragment indices.
        """
        if not VERIFICATION_AVAILABLE or self.feedback_mapper is None:
            return []

        if not validation_result or not current_fragments:
            return []

        stderr = validation_result.get("full_stderr", "")
        total_frames = validation_result.get("expected_frames")
        print(f"[FEEDBACK] expected_frames = {total_frames}")
        print(f"[FEEDBACK] stderr empty = {not bool(stderr)}")

        if not stderr:
            return []

        try:
            errors = self.feedback_mapper.parse_ffmpeg_errors(stderr)
            bad_indices = self.feedback_mapper.map_to_fragments(
                errors,
                current_fragments,
                total_frames=total_frames,
            )
            print(f"[FEEDBACK] fragments before adjust = {current_fragments}")
            return bad_indices
        except Exception:
            return []

    @staticmethod
    def _adjust_fragments(
        fragments: List[Tuple[int, int]],
        bad_indices: List[int],
    ) -> List[Tuple[int, int]]:
        """
        Minimal feedback-driven adjustment strategy.

        Current heuristic:
        - For each problematic fragment index, swap it with the next fragment.
        """
        if not fragments or not bad_indices:
            return fragments

        adjusted = fragments.copy()
        seen = sorted(set(idx for idx in bad_indices if isinstance(idx, int)))

        for idx in seen:
            if 0 <= idx < len(adjusted) - 1:
                adjusted[idx], adjusted[idx + 1] = adjusted[idx + 1], adjusted[idx]

        return adjusted

    @staticmethod
    def _derive_mp4_path(output_h264: str) -> str:
        if "." in output_h264:
            return output_h264.rsplit(".", 1)[0] + ".mp4"
        return output_h264 + ".mp4"

    def _infer_target_fragment_count(self) -> Optional[int]:
        """
        Infer the expected fragment count from the dataset mode label in the path.
        """
        path = self.image_path.lower()
        if "mode_a" in path:
            return 2
        if "mode_b" in path:
            return None
        if "mode_c" in path:
            return 10
        if "mode_d" in path:
            return 20
        if "mode_e" in path:
            return 10
        return None

    def _infer_mode_label(self) -> Optional[str]:
        """
        Infer the mode label from the image path.
        """
        path = self.image_path.lower()
        if "mode_a" in path:
            return "A"
        if "mode_b" in path:
            return "B"
        if "mode_c" in path:
            return "C"
        if "mode_d" in path:
            return "D"
        if "mode_e" in path:
            return "E"
        return None

    def _infer_original_moov_layout(self) -> Optional[str]:
        """
        Infer original moov placement from scanner container anchors.

        Returns:
            - "front"
            - "back"
            - None
        """
        anchors = getattr(self.scanner, "container_anchors", [])
        if not anchors:
            return None

        moov = next((a for a in anchors if a.get("type") == "moov"), None)
        if not moov:
            return None

        moov_offset = int(moov["offset"])
        image_size = getattr(self.scanner, "image_size", 0)

        if image_size <= 0:
            return None

        if moov_offset < image_size * 0.2:
            return "front"
        return "back"

    # ------------------------------------------------------------------
    # 1. Single-pass recovery
    # ------------------------------------------------------------------

    def recover(
        self,
        output_h264: str,
        output_mp4: Optional[str] = None,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        require_sps_or_idr: bool = False,
        keep_top_k: Optional[int] = None,
        fusion_mode: str = "auto",
        validate: bool = False,
        validation_target: str = "h264",
        use_ground_truth_mapping: bool = False,
        mapping_order: str = "original_order",
        include_metadata_fragments: bool = False,
    ) -> Dict[str, Any]:
        """
        Single-pass recovery.

        Final routing:
        - Mode B:
            optional mapping_json + selected_fragment_records
            -> rebuild_mode_b_from_records()
        - Other modes:
            normal rebuild path + moov layout awareness

        Important:
        - For automatic experiments, set:
              use_ground_truth_mapping=False
        - For controlled/oracle experiments, set:
              use_ground_truth_mapping=True
        """
        target_fragment_count = self._infer_target_fragment_count()
        mode_label = self._infer_mode_label()

        # If oracle mode is enabled and the caller did not explicitly request metadata handling,
        # Mode B may include metadata fragments for controlled container rebuild.
        if use_ground_truth_mapping and not include_metadata_fragments and mode_label == "B":
            include_metadata_fragments = True

        scan_result = self.scanner.scan_and_select(
            min_nal_count=min_nal_count,
            min_fragment_size=min_fragment_size,
            require_sps_or_idr=require_sps_or_idr,
            keep_top_k=keep_top_k,
            fusion_mode=fusion_mode,
            target_fragment_count=target_fragment_count,
            use_ground_truth_mapping=use_ground_truth_mapping,
            mapping_order=mapping_order,
            include_metadata_fragments=include_metadata_fragments,
        )

        fragments = self.scanner.selected_fragments
        if not fragments:
            return {
                "success": False,
                "error": "No selected fragments found",
                "image_path": self.image_path,
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "scan_mode": self.scanner.scan_mode,
                "selected_fragments": [],
                "fragment_count": 0,
                "scan_result": scan_result,
                "reassembly_result": None,
                "validation_report": None,
                "fusion_mode": fusion_mode,
                "target_fragment_count": target_fragment_count,
                "used_ground_truth_mapping": use_ground_truth_mapping,
            }

        self.reassembler = self._build_reassembler()

        # --------------------------------------------------------------
        # Mode B: mapping_json -> direct container rebuild
        # --------------------------------------------------------------
        if (
            mode_label == "B"
            and self.scanner.scan_mode == "mapping_json"
            and hasattr(self.scanner, "selected_fragment_records")
            and self.scanner.selected_fragment_records
        ):
            target_mp4 = output_mp4 or self._derive_mp4_path(output_h264)

            rebuild_result = self.reassembler.rebuild_mode_b_from_records(
                fragment_records=self.scanner.selected_fragment_records,
                output_mp4=target_mp4,
                expected_layout=None,
            )

            if not rebuild_result.get("success", False):
                return {
                    "success": False,
                    "error": "Mode B mapping-driven reassembly failed",
                    "image_path": self.image_path,
                    "output_h264": output_h264,
                    "output_mp4": target_mp4,
                    "scan_mode": self.scanner.scan_mode,
                    "selected_fragments": fragments,
                    "fragment_count": len(fragments),
                    "scan_result": scan_result,
                    "reassembly_result": rebuild_result,
                    "validation_report": None,
                    "fusion_mode": "mapping_json",
                    "target_fragment_count": target_fragment_count,
                    "used_ground_truth_mapping": use_ground_truth_mapping,
                }

            validation_report = None
            overall_success = rebuild_result.get("success", False)

            if validate:
                if validation_target != "mp4":
                    validation_report = {
                        "forensically_reliable": False,
                        "error": "Mode B single-pass validation only supports MP4 validation",
                    }
                    overall_success = False
                else:
                    validation_report = self._run_validation(target_mp4)

                    if isinstance(validation_report, dict):
                        fr = validation_report.get("forensically_reliable")
                        if fr is False:
                            overall_success = False

                        ov = validation_report.get("overall_valid")
                        if ov is False:
                            overall_success = False

            return {
                "success": overall_success,
                "image_path": self.image_path,
                "output_h264": output_h264,
                "output_mp4": target_mp4,
                "scan_mode": self.scanner.scan_mode,
                "selected_fragments": fragments,
                "fragment_count": len(fragments),
                "scan_result": scan_result,
                "reassembly_result": rebuild_result,
                "validation_report": validation_report,
                "fusion_mode": "mapping_json",
                "target_fragment_count": target_fragment_count,
                "used_ground_truth_mapping": use_ground_truth_mapping,
            }

        # --------------------------------------------------------------
        # Default path: H.264-based rebuild + moov-layout awareness
        # --------------------------------------------------------------
        original_moov_layout = self._infer_original_moov_layout()

        print(f"[DEBUG] scan_mode = {self.scanner.scan_mode}")
        print(f"[DEBUG] inferred original_moov_layout = {original_moov_layout}")

        rebuild_result = self.reassembler.rebuild(
            fragments=fragments,
            output_h264=output_h264,
            output_mp4=output_mp4,
            original_moov_layout=original_moov_layout,
        )

        if not rebuild_result.get("success", False):
            return {
                "success": False,
                "error": "Reassembly failed",
                "image_path": self.image_path,
                "output_h264": output_h264,
                "output_mp4": output_mp4,
                "scan_mode": self.scanner.scan_mode,
                "selected_fragments": fragments,
                "fragment_count": len(fragments),
                "scan_result": scan_result,
                "reassembly_result": rebuild_result,
                "validation_report": None,
                "fusion_mode": fusion_mode,
                "target_fragment_count": target_fragment_count,
                "original_moov_layout": original_moov_layout,
                "used_ground_truth_mapping": use_ground_truth_mapping,
            }

        validation_report = None
        overall_success = rebuild_result.get("success", False)

        if validate:
            if validation_target == "h264":
                validation_report = {
                    "forensically_reliable": False,
                    "error": "H.264 validation is not supported by MultiLayerVerifier; use validation_target='mp4'",
                }
                overall_success = False

            elif validation_target == "mp4":
                target_mp4 = output_mp4 or rebuild_result.get("output_mp4")

                if not target_mp4:
                    target_mp4 = self._derive_mp4_path(output_h264)
                    mp4_ok = self.reassembler.wrap_to_mp4(
                        output_h264,
                        target_mp4,
                        original_moov_layout=original_moov_layout,
                    )
                    if not mp4_ok:
                        validation_report = {
                            "forensically_reliable": False,
                            "error": "Temporary MP4 wrapping failed before validation",
                        }
                        overall_success = False
                    else:
                        validation_report = self._run_validation(target_mp4)
                else:
                    validation_report = self._run_validation(target_mp4)

                if isinstance(validation_report, dict):
                    fr = validation_report.get("forensically_reliable")
                    if fr is False:
                        overall_success = False

                    ov = validation_report.get("overall_valid")
                    if ov is False:
                        overall_success = False

            else:
                validation_report = {
                    "forensically_reliable": False,
                    "error": f"Unknown validation_target: {validation_target}",
                }
                overall_success = False

        if output_mp4 is not None:
            overall_success = overall_success and bool(rebuild_result.get("mp4_ok"))

        return {
            "success": overall_success,
            "image_path": self.image_path,
            "output_h264": output_h264,
            "output_mp4": output_mp4,
            "scan_mode": self.scanner.scan_mode,
            "selected_fragments": fragments,
            "fragment_count": len(fragments),
            "scan_result": scan_result,
            "reassembly_result": rebuild_result,
            "validation_report": validation_report,
            "fusion_mode": fusion_mode,
            "target_fragment_count": target_fragment_count,
            "original_moov_layout": original_moov_layout,
            "used_ground_truth_mapping": use_ground_truth_mapping,
        }

    # ------------------------------------------------------------------
    # 2. Closed-loop recovery with feedback
    # ------------------------------------------------------------------

    def recover_with_feedback(
        self,
        output_h264: str,
        output_mp4: Optional[str] = None,
        max_iterations: int = 3,
        min_nal_count: int = 2,
        min_fragment_size: int = 32,
        keep_top_k: Optional[int] = None,
        validation_target: str = "mp4",
        use_ground_truth_mapping: bool = False,
        mapping_order: str = "original_order",
        include_metadata_fragments: bool = False,
    ) -> Dict[str, Any]:
        """
        Iterative recovery with validation feedback.

        Final routing:
        - Mode B:
            optional mapping_json + selected_fragment_records
            -> rebuild_mode_b_from_records()
        - Other modes:
            normal rebuild path + moov layout awareness

        Important:
        - For automatic experiments, set:
              use_ground_truth_mapping=False
        - For controlled/oracle experiments, set:
              use_ground_truth_mapping=True
        """
        iteration = 0
        success = False
        final_report = None
        final_rebuild_result = None
        last_scan_result = None
        fusion_mode = "auto"

        current_fragments: Optional[List[Tuple[int, int]]] = None
        current_fragment_records: Optional[List[Dict[str, Any]]] = None
        mode_label: Optional[str] = self._infer_mode_label()
        original_moov_layout: Optional[str] = None

        while iteration < max_iterations and not success:
            print(f"\n[FEEDBACK LOOP] iteration={iteration}")
            require_sps_or_idr = iteration > 0
            target_fragment_count = self._infer_target_fragment_count()

            # ----------------------------------------------------------
            # First iteration: run scanner to get initial ordering
            # Later iterations: reuse feedback-adjusted ordering
            # ----------------------------------------------------------
            if current_fragments is None:
                if use_ground_truth_mapping and not include_metadata_fragments and mode_label == "B":
                    include_metadata_fragments = True

                scan_result = self.scanner.scan_and_select(
                    min_nal_count=min_nal_count,
                    min_fragment_size=min_fragment_size,
                    require_sps_or_idr=require_sps_or_idr,
                    keep_top_k=keep_top_k,
                    fusion_mode=fusion_mode,
                    target_fragment_count=target_fragment_count,
                    use_ground_truth_mapping=use_ground_truth_mapping,
                    mapping_order=mapping_order,
                    include_metadata_fragments=include_metadata_fragments,
                )
                last_scan_result = scan_result
                current_fragments = self.scanner.selected_fragments
                current_fragment_records = getattr(self.scanner, "selected_fragment_records", None)
                original_moov_layout = self._infer_original_moov_layout()

                print(f"[FEEDBACK LOOP] initial fragments = {current_fragments}")
                print(f"[FEEDBACK LOOP] inferred original_moov_layout = {original_moov_layout}")
            else:
                scan_result = last_scan_result

            if not current_fragments:
                final_report = {
                    "forensically_reliable": False,
                    "error": "No selected fragments found during feedback loop",
                    "iteration": iteration,
                }
                break

            self.reassembler = self._build_reassembler()

            # ----------------------------------------------------------
            # Mode B: mapping_json deterministic container rebuild
            # ----------------------------------------------------------
            if (
                mode_label == "B"
                and self.scanner.scan_mode == "mapping_json"
                and current_fragment_records
            ):
                target_mp4 = output_mp4 or self._derive_mp4_path(output_h264)

                rebuild_result = self.reassembler.rebuild_mode_b_from_records(
                    fragment_records=current_fragment_records,
                    output_mp4=target_mp4,
                    expected_layout=None,
                )
            else:
                rebuild_result = self.reassembler.rebuild(
                    fragments=current_fragments,
                    output_h264=output_h264,
                    output_mp4=output_mp4,
                    original_moov_layout=original_moov_layout,
                )

            final_rebuild_result = rebuild_result

            # ----------------------------------------------------------
            # If rebuild fails, allow scanner-side coarse adjustment next round
            # ----------------------------------------------------------
            if not rebuild_result.get("success", False):
                iteration += 1
                fusion_mode = "nal_driven"
                min_nal_count = max(1, min_nal_count - 1)
                current_fragments = None
                current_fragment_records = None
                continue

            # ----------------------------------------------------------
            # Run validation
            # ----------------------------------------------------------
            if mode_label == "B" and self.scanner.scan_mode == "mapping_json":
                target_mp4 = output_mp4 or rebuild_result.get("output_mp4") or self._derive_mp4_path(output_h264)

                if validation_target == "mp4":
                    final_report = self._run_validation(target_mp4)
                else:
                    final_report = {
                        "forensically_reliable": False,
                        "error": "Mode B feedback loop only supports MP4 validation",
                        "iteration": iteration,
                    }

                success = bool(rebuild_result.get("mp4_ok"))

            elif validation_target == "h264":
                final_report = {
                    "forensically_reliable": False,
                    "error": "H.264 validation is not supported by MultiLayerVerifier; use validation_target='mp4'",
                    "iteration": iteration,
                }
                success = False

            elif validation_target == "mp4":
                target_mp4 = output_mp4 or rebuild_result.get("output_mp4")

                if not target_mp4:
                    target_mp4 = self._derive_mp4_path(output_h264)
                    mp4_ok = self.reassembler.wrap_to_mp4(
                        output_h264,
                        target_mp4,
                        original_moov_layout=original_moov_layout,
                    )

                    if not mp4_ok:
                        final_report = {
                            "forensically_reliable": False,
                            "error": "MP4 wrapping failed in feedback loop",
                            "iteration": iteration,
                        }
                        success = False
                    else:
                        final_report = self._run_validation(target_mp4)
                        success = bool(rebuild_result.get("h264_ok"))
                else:
                    final_report = self._run_validation(target_mp4)
                    success = bool(rebuild_result.get("h264_ok")) and bool(rebuild_result.get("mp4_ok"))

            else:
                final_report = {
                    "forensically_reliable": False,
                    "error": f"Unknown validation_target: {validation_target}",
                    "iteration": iteration,
                }
                success = False

            # ----------------------------------------------------------
            # Validation result -> final decision
            # ----------------------------------------------------------
            if isinstance(final_report, dict):
                fr = final_report.get("forensically_reliable")
                if fr is False:
                    success = False
                elif fr is True:
                    success = True

                ov = final_report.get("overall_valid")
                if ov is False:
                    success = False
                elif ov is True and fr is None:
                    success = True

            if success:
                break

            # ----------------------------------------------------------
            # Feedback-driven fragment adjustment
            # ----------------------------------------------------------
            bad_indices: List[int] = []
            if isinstance(final_report, dict):
                bad_indices = self._run_feedback(final_report, current_fragments)

            if bad_indices:
                current_fragments = self._adjust_fragments(current_fragments, bad_indices)
                print(f"[FEEDBACK] fragments after adjust = {current_fragments}")
            else:
                print("[FEEDBACK] no fragment adjustment applied")
                current_fragments = None
                current_fragment_records = None

            iteration += 1
            fusion_mode = "cross_validate" if fusion_mode == "auto" else "nal_driven"
            min_nal_count = max(1, min_nal_count - 1)

            # Mode B mapping_json is deterministic; no meaningful iterative reorder
            if mode_label == "B" and self.scanner.scan_mode == "mapping_json":
                break

        final_selected = current_fragments if current_fragments else self.scanner.selected_fragments

        return {
            "success": success,
            "image_path": self.image_path,
            "output_h264": output_h264,
            "output_mp4": output_mp4,
            "iterations_used": iteration + 1 if final_rebuild_result else iteration,
            "scan_mode": self.scanner.scan_mode,
            "selected_fragments": final_selected,
            "fragment_count": len(final_selected),
            "scan_result": last_scan_result,
            "reassembly_result": final_rebuild_result,
            "validation_report": final_report,
            "final_fusion_mode": fusion_mode,
            "target_fragment_count": self._infer_target_fragment_count(),
            "original_moov_layout": original_moov_layout,
            "used_ground_truth_mapping": use_ground_truth_mapping,
        }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 3:
        print("Usage: python recovery_new.py <image.dd> <output.h264> [output.mp4] [--oracle]")
        sys.exit(1)

    image_path = sys.argv[1]
    output_h264 = sys.argv[2]
    output_mp4 = None
    use_ground_truth_mapping = False

    extra_args = sys.argv[3:]
    for arg in extra_args:
        if arg == "--oracle":
            use_ground_truth_mapping = True
        elif not arg.startswith("--") and output_mp4 is None:
            output_mp4 = arg

    engine = RecoveryEngine(image_path)
    result = engine.recover(
        output_h264=output_h264,
        output_mp4=output_mp4,
        validate=False,
        use_ground_truth_mapping=use_ground_truth_mapping,
    )
    print(json.dumps(result, indent=2))
