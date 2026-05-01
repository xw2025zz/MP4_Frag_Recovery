#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

from recovery.recovery_engine import RecoveryEngine


class MP4RebuilderAblation:
    def __init__(
        self,
        dd_path: str,
        output_root: str = "ablation_outputs/with_feedback",
        feedback_enabled: bool = True,
        max_iterations: int = 3,
    ):
        self.dd_path = Path(dd_path).resolve()
        self.output_root = Path(output_root).resolve()
        self.feedback_enabled = feedback_enabled
        self.max_iterations = max_iterations if feedback_enabled else 0

    def _get_output_mp4_path(self) -> Path:
        parts = self.dd_path.parts

        try:
            dataset_idx = parts.index("dataset")
            relative = Path(*parts[dataset_idx + 1:-1])
        except ValueError:
            relative = Path(self.dd_path.parent.name) if self.dd_path.parent.name else Path()

        stem = self.dd_path.stem
        return self.output_root / relative / f"rebuilt_{stem}.mp4"

    def _get_result_json_path(self) -> Path:
        output_mp4 = self._get_output_mp4_path()
        return output_mp4.parent / "recovery_result.json"

    def _save_result_json(self, result: dict) -> None:
        result_path = self._get_result_json_path()
        result_path.parent.mkdir(parents=True, exist_ok=True)

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _wrap_h264_to_mp4(h264_path: Path, output_mp4: Path) -> tuple[bool, str | None]:
        cmd = [
            "ffmpeg",
            "-y",
            "-fflags",
            "+genpts",
            "-i",
            str(h264_path),
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            return False, "ffmpeg timed out"

        if proc.returncode != 0:
            return False, proc.stderr

        return output_mp4.exists(), None

    def rebuild(self, keep_h264: bool = True) -> bool:
        output_mp4 = self._get_output_mp4_path()
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        h264_path = output_mp4.with_suffix(".h264")

        recovery_result = {
            "dd_path": str(self.dd_path),
            "output_root": str(self.output_root),
            "output_mp4": str(output_mp4),
            "intermediate_h264": str(h264_path),

            "feedback_enabled": self.feedback_enabled,
            "setting": "with_feedback" if self.feedback_enabled else "without_feedback",
            "requested_max_iterations": self.max_iterations,

            "scan_mode": None,
            "fragment_count": 0,
            "selected_fragments": [],
            "reassembly_result": None,
            "iterations_used": 0 if not self.feedback_enabled else None,
            "validation_report": None,
            "final_fusion_mode": "static_reassembly_only" if not self.feedback_enabled else None,

            "success": False,
            "error": None,
            "ffmpeg_stderr": None,
        }

        try:
            print("=" * 80)
            print("[ABLATION] Input DD:", self.dd_path)
            print("[ABLATION] Output MP4:", output_mp4)
            print("[ABLATION] Intermediate H264:", h264_path)
            print("[ABLATION] Feedback enabled:", self.feedback_enabled)
            print("[ABLATION] Max iterations:", self.max_iterations)
            print("=" * 80)

            engine = RecoveryEngine(str(self.dd_path))

            # ============================================================
            # WITH FEEDBACK: proposed closed-loop recovery
            # ============================================================
            if self.feedback_enabled:
                print("[ABLATION] Running recovery WITH decoder feedback")

                result = engine.recover_with_feedback(
                    output_h264=str(h264_path),
                    output_mp4=str(output_mp4),
                    max_iterations=self.max_iterations,
                    keep_top_k=None,
                    validation_target="mp4",
                )

            # ============================================================
            # WITHOUT FEEDBACK: static single-pass recovery baseline
            # Important:
            #   Do NOT pass output_mp4 here.
            #   Let recover() generate H.264 first, then this wrapper tries
            #   a uniform fallback MP4 wrapping step.
            # ============================================================
            else:
                print("[ABLATION] Running recovery WITHOUT decoder feedback")

                result = engine.recover(
                    output_h264=str(h264_path),
                    output_mp4=None,
                    keep_top_k=None,
                    validate=False,
                )

                result["feedback_enabled"] = False
                result["iterations_used"] = 0
                result["final_fusion_mode"] = "static_reassembly_only"

            # ============================================================
            # Copy metadata from engine result
            # ============================================================
            recovery_result["scan_mode"] = result.get("scan_mode")
            recovery_result["fragment_count"] = result.get("fragment_count", 0)
            recovery_result["selected_fragments"] = result.get("selected_fragments", [])
            recovery_result["reassembly_result"] = result.get("reassembly_result")
            recovery_result["iterations_used"] = result.get("iterations_used", recovery_result["iterations_used"])
            recovery_result["validation_report"] = result.get("validation_report")
            recovery_result["final_fusion_mode"] = result.get(
                "final_fusion_mode",
                recovery_result["final_fusion_mode"],
            )

            # ============================================================
            # Do not immediately fail if result["success"] is False.
            # In ablation, the engine may still produce H.264 even if MP4
            # wrapping or validation failed internally.
            # ============================================================
            if not result.get("success"):
                print("[WARN] Engine reported recovery failure")

                if result.get("error"):
                    print("[WARN] Error:", result.get("error"))
                if result.get("scan_mode"):
                    print("[WARN] Scan mode:", result.get("scan_mode"))
                if result.get("selected_fragments"):
                    print("[WARN] Selected fragments:", result.get("selected_fragments"))
                if result.get("reassembly_result"):
                    print("[WARN] Reassembly result:", result.get("reassembly_result"))
                if result.get("validation_report"):
                    print("[WARN] Validation report:", result.get("validation_report"))

                if not h264_path.exists() and not output_mp4.exists():
                    recovery_result["error"] = result.get(
                        "error",
                        "Recovery failed and no output artifact was produced",
                    )
                    return False

                print("[WARN] Continuing because an output artifact exists")

            # ============================================================
            # Case 1: direct MP4 bypass
            # ============================================================
            reassembly_result = result.get("reassembly_result") or {}
            mode = reassembly_result.get("mode")

            if mode == "direct_mp4_bypass":
                bypass_mp4 = Path(reassembly_result.get("output_mp4", str(output_mp4)))

                print("[INFO] Direct MP4 bypass used")
                print("[INFO] Rebuilt MP4:", bypass_mp4)

                if bypass_mp4.exists():
                    recovery_result["success"] = True
                    return True

                recovery_result["error"] = "Bypass mode reported success, but MP4 file is missing"
                return False

            # ============================================================
            # Case 2: MP4 already exists
            # ============================================================
            if output_mp4.exists():
                print("[INFO] Rebuilt MP4 already exists:", output_mp4)
                recovery_result["success"] = True

                if not keep_h264 and h264_path.exists():
                    h264_path.unlink()

                return True

            # ============================================================
            # Case 3: fallback wrap H.264 into MP4
            # ============================================================
            print("[INFO] Checking intermediate H.264:", h264_path)

            if not h264_path.exists():
                recovery_result["error"] = "Expected intermediate H.264 file not found"
                print("[ERROR] Intermediate H.264 file missing")
                return False

            print("[INFO] Fallback wrapping H.264 into MP4")

            ok, err = self._wrap_h264_to_mp4(h264_path, output_mp4)

            if not ok:
                print("[ERROR] ffmpeg wrapping failed")
                if err:
                    print(err)

                recovery_result["error"] = "ffmpeg wrapping failed"
                recovery_result["ffmpeg_stderr"] = err
                return False

            if not keep_h264 and h264_path.exists():
                h264_path.unlink()

            print("[INFO] Rebuilt MP4:", output_mp4)
            recovery_result["success"] = True
            return True

        except Exception as e:
            recovery_result["error"] = str(e)
            print("[ERROR]", e)
            traceback.print_exc()
            return False

        finally:
            self._save_result_json(recovery_result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MP4 rebuilder for decoder-feedback ablation experiment."
    )

    parser.add_argument(
        "dd_path",
        help="Path to fragmented disk image (.dd)",
    )

    parser.add_argument(
        "output_root",
        nargs="?",
        default=None,
        help="Output root directory. If omitted, selected automatically.",
    )

    parser.add_argument(
        "--disable-feedback",
        action="store_true",
        help="Disable decoder feedback refinement. Used for ablation baseline.",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum feedback iterations when feedback is enabled. Default: 3.",
    )

    parser.add_argument(
        "--no-keep-h264",
        action="store_true",
        help="Delete intermediate .h264 after MP4 reconstruction.",
    )

    args = parser.parse_args()

    feedback_enabled = not args.disable_feedback

    if args.output_root is None:
        output_root = (
            "ablation_outputs/with_feedback"
            if feedback_enabled
            else "ablation_outputs/without_feedback"
        )
    else:
        output_root = args.output_root

    rebuilder = MP4RebuilderAblation(
        dd_path=args.dd_path,
        output_root=output_root,
        feedback_enabled=feedback_enabled,
        max_iterations=args.max_iterations,
    )

    ok = rebuilder.rebuild(
        keep_h264=not args.no_keep_h264,
    )

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
