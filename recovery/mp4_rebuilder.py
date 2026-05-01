#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import subprocess
import traceback
from pathlib import Path

from recovery.recovery_engine import RecoveryEngine


class MP4Rebuilder:
    def __init__(self, dd_path: str, output_root: str = "output"):
        self.dd_path = Path(dd_path).resolve()
        self.output_root = Path(output_root).resolve()

    def _get_output_mp4_path(self) -> Path:
        """
        Preserve dataset-relative structure when possible.

        Example:
        dataset/video_sample_01/mode_A/v1_frag_light.dd
        ->
        output/video_sample_01/mode_A/rebuilt_v1_frag_light.mp4
        """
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

    def rebuild(self, keep_h264: bool = True) -> bool:
        """
        Full rebuild pipeline:
        1. use RecoveryEngine to recover candidate
        2. if direct_mp4_bypass: accept produced MP4 directly
        3. otherwise ensure .h264 exists and wrap into .mp4 if needed
        4. save recovery_result.json
        """
        output_mp4 = self._get_output_mp4_path()
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        h264_path = output_mp4.with_suffix(".h264")

        recovery_result = {
            "dd_path": str(self.dd_path),
            "output_root": str(self.output_root),
            "output_mp4": str(output_mp4),
            "intermediate_h264": str(h264_path),
            "scan_mode": None,
            "fragment_count": 0,
            "selected_fragments": [],
            "reassembly_result": None,
            "iterations_used": None,
            "validation_report": None,
            "final_fusion_mode": None,
            "success": False,
            "error": None,
            "ffmpeg_stderr": None,
        }

        try:
            engine = RecoveryEngine(str(self.dd_path))
            result = engine.recover_with_feedback(
                output_h264=str(h264_path),
                output_mp4=str(output_mp4),
                max_iterations=3,
                keep_top_k=None,
                validation_target="mp4",
            )

            recovery_result["scan_mode"] = result.get("scan_mode")
            recovery_result["fragment_count"] = result.get("fragment_count", 0)
            recovery_result["selected_fragments"] = result.get("selected_fragments", [])
            recovery_result["reassembly_result"] = result.get("reassembly_result")
            recovery_result["iterations_used"] = result.get("iterations_used")
            recovery_result["validation_report"] = result.get("validation_report")
            recovery_result["final_fusion_mode"] = result.get("final_fusion_mode")

            if not result.get("success"):
                print("[ERROR] Recovery failed")
                if result.get("error"):
                    print("[ERROR]", result["error"])
                if result.get("scan_mode"):
                    print("[ERROR] Scan mode:", result.get("scan_mode"))
                if result.get("selected_fragments"):
                    print("[ERROR] Selected fragments:", result.get("selected_fragments"))
                if result.get("reassembly_result"):
                    print("[ERROR] Reassembly result:", result.get("reassembly_result"))
                if result.get("validation_report"):
                    print("[ERROR] Validation report:", result.get("validation_report"))

                recovery_result["error"] = result.get("error", "Recovery failed")
                return False

            print(f"[INFO] Scan mode: {result.get('scan_mode')}")
            print(f"[INFO] Selected fragments: {result.get('fragment_count')}")
            print(f"[INFO] Iterations used: {result.get('iterations_used')}")
            print(f"[INFO] Final fusion mode: {result.get('final_fusion_mode')}")

            reassembly_result = result.get("reassembly_result") or {}
            mode = reassembly_result.get("mode")

            # ------------------------------------------------------------
            # Case 1: direct MP4 bypass
            # ------------------------------------------------------------
            if mode == "direct_mp4_bypass":
                bypass_mp4 = reassembly_result.get("output_mp4", str(output_mp4))

                print("[INFO] Direct MP4 bypass used")
                print(f"[INFO] Rebuilt MP4: {bypass_mp4}")

                if Path(bypass_mp4).exists():
                    recovery_result["success"] = True
                    return True

                recovery_result["error"] = "Bypass mode reported success, but MP4 file is missing"
                print("[ERROR] Bypass MP4 file missing")
                return False

            # ------------------------------------------------------------
            # Case 2: normal rebuild
            # ------------------------------------------------------------
            if output_mp4.exists():
                print(f"[INFO] Rebuilt MP4: {output_mp4}")
                recovery_result["success"] = True

                if not keep_h264 and h264_path.exists():
                    h264_path.unlink()

                return True

            # Fallback: if MP4 does not exist but H.264 exists, wrap manually
            print(f"[INFO] Intermediate H.264: {h264_path}")

            if not h264_path.exists():
                recovery_result["error"] = "Expected intermediate H.264 file not found"
                print("[ERROR] Intermediate H.264 file missing")
                return False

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
                print("[ERROR] ffmpeg timed out")
                recovery_result["error"] = "ffmpeg timed out"
                return False

            if proc.returncode != 0:
                print("[ERROR] ffmpeg error:")
                print(proc.stderr)
                recovery_result["error"] = "ffmpeg failed"
                recovery_result["ffmpeg_stderr"] = proc.stderr
                return False

            if not keep_h264 and h264_path.exists():
                h264_path.unlink()

            print(f"[INFO] Rebuilt MP4: {output_mp4}")
            recovery_result["success"] = True
            return True

        except Exception as e:
            recovery_result["error"] = str(e)
            print("[ERROR]", e)
            traceback.print_exc()
            return False

        finally:
            self._save_result_json(recovery_result)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python mp4_rebuilder.py <image.dd> [output_root]")
        sys.exit(1)

    dd_path = sys.argv[1]
    output_root = sys.argv[2] if len(sys.argv) > 2 else "output"

    rebuilder = MP4Rebuilder(dd_path, output_root)
    ok = rebuilder.rebuild(keep_h264=True)

    if not ok:
        sys.exit(1)
