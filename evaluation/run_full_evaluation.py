import subprocess
from pathlib import Path

DATASET_ROOT = Path("dataset")
OUTPUT_ROOT = Path("output")
CSV_PATH = Path("evaluation/evaluation_results.csv")

MODES = ["mode_A", "mode_B", "mode_C", "mode_D", "mode_E"]

def run():
    for sample_dir in sorted(DATASET_ROOT.glob("video_sample_*")):
        sample_name = sample_dir.name
        for mode in MODES:
            rebuilt_dir = OUTPUT_ROOT / sample_name / mode
            result_json = rebuilt_dir / "recovery_result.json"

            rebuilt_files = list(rebuilt_dir.glob("*.mp4"))
            if not rebuilt_files:
                print(f"[SKIP] no mp4: {sample_name} {mode}")
                continue

            rebuilt = rebuilt_files[0]

            if not result_json.exists():
                print(f"[SKIP] no result_json: {sample_name} {mode}")
                continue

            print(f"[RUN] {sample_name} {mode}")

            cmd = [
                "python", "evaluation/evaluator.py",
                "--sample-dir", str(sample_dir),
                "--mode", mode,
                "--rebuilt", str(rebuilt),
                "--result-json", str(result_json),
                "--csv", str(CSV_PATH)
            ]
            subprocess.run(cmd)

if __name__ == "__main__":
    run()
