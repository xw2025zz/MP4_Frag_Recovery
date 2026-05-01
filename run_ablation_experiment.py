import csv
from pathlib import Path
from recovery.recovery_engine import RecoveryEngine

DATASET_ROOT = Path("dataset")
OUTPUT_ROOT = Path("output_ablation")

MODES = ["mode_A", "mode_B", "mode_C", "mode_D", "mode_E"]

def extract_video_name(dd_path):
    return dd_path.stem.split("_")[0]

def run_single(dd_path, feedback_enabled):
    engine = RecoveryEngine(str(dd_path))

    output_dir = OUTPUT_ROOT / ("with_feedback" if feedback_enabled else "without_feedback") / dd_path.parent.name
    output_dir.mkdir(parents=True, exist_ok=True)

    h264_path = output_dir / f"{dd_path.stem}.h264"
    mp4_path = output_dir / f"{dd_path.stem}.mp4"

    if feedback_enabled:
        result = engine.recover_with_feedback(
            output_h264=str(h264_path),
            output_mp4=str(mp4_path),
            max_iterations=3,
        )
    else:
        result = engine.recover(
            output_h264=str(h264_path),
            output_mp4=None,   # ⭐ baseline关键点
            validate=False
        )

    # fallback wrap
    if not mp4_path.exists() and h264_path.exists():
        import subprocess
        subprocess.run([
            "ffmpeg", "-y",
            "-fflags", "+genpts",
            "-i", str(h264_path),
            "-c:v", "copy",
            "-movflags", "+faststart",
            str(mp4_path)
        ])

    validation = result.get("validation_report") or {}

    return {
        "sample_id": dd_path.parent.parent.name,
        "mode": dd_path.parent.name,
        "video_name": extract_video_name(dd_path),
        "feedback_enabled": feedback_enabled,
        "playback_integrity": validation.get("decode_success_rate", 0),
        "frame_recovery_rate": validation.get("decode_success_rate", 0),
        "success": mp4_path.exists(),
        "iterations_used": result.get("iterations_used", 0),
        "fragment_count": result.get("fragment_count", 0),
    }

def run_all(feedback_enabled, csv_path):
    rows = []

    for sample_dir in sorted(DATASET_ROOT.glob("video_sample_*")):
        for mode in MODES:
            dd_files = list((sample_dir / mode).glob("*.dd"))

            for dd in dd_files:
                print(f"[RUN] {dd} | feedback={feedback_enabled}")
                row = run_single(dd, feedback_enabled)
                rows.append(row)

    # write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] CSV saved to {csv_path}")

if __name__ == "__main__":
    run_all(False, "without_feedback.csv")
    run_all(True, "with_feedback.csv")
