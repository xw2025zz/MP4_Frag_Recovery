#!/bin/bash

# ============================================================
# Run baseline evaluation for all MP4 fragmented disk images
# and record runtime for each sample/mode.
# ============================================================

DATASET_ROOT="/root/mp4_frag_recovery/dataset"
OUTPUT_ROOT="./baseline_outputs"
BASELINE_EVALUATOR="./baseline/baseline_evaluator.py"
SAMPLE=""

# -----------------------------
# Parse command line arguments
# -----------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset-root)
            DATASET_ROOT="$2"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --evaluator)
            BASELINE_EVALUATOR="$2"
            shift 2
            ;;
        --sample)
            SAMPLE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--dataset-root PATH] [--output-root PATH] [--evaluator PATH] [--sample video_sample_01]"
            exit 1
            ;;
    esac
done

# -----------------------------
# Prepare output
# -----------------------------
mkdir -p "$OUTPUT_ROOT"

TIME_CSV="$OUTPUT_ROOT/baseline_runtime_results.csv"

echo "Sample,Mode,DD_File,Runtime_s,Status" > "$TIME_CSV"

# -----------------------------
# Check evaluator exists
# -----------------------------
if [ ! -f "$BASELINE_EVALUATOR" ]; then
    echo "Error: baseline evaluator not found: $BASELINE_EVALUATOR"
    exit 1
fi

# -----------------------------
# Function: run one .dd file
# -----------------------------
run_one_dd() {
    local sample_name="$1"
    local mode="$2"
    local dd_file="$3"

    echo "----------------------------------------"
    echo "Sample: $sample_name"
    echo "Mode:   $mode"
    echo "DD:     $dd_file"

    start_time=$(date +%s.%N)

    python "$BASELINE_EVALUATOR" "$dd_file" --output "$OUTPUT_ROOT"
    status_code=$?

    end_time=$(date +%s.%N)

    runtime=$(python - <<EOF
start = float("$start_time")
end = float("$end_time")
print(round(end - start, 3))
EOF
)

    if [ "$status_code" -eq 0 ]; then
        status="success"
    else
        status="failed"
    fi

    echo "$sample_name,$mode,$dd_file,$runtime,$status" >> "$TIME_CSV"

    echo "Runtime: ${runtime}s"
    echo "Status:  $status"
}

# -----------------------------
# Run all samples or one sample
# -----------------------------
if [ -z "$SAMPLE" ]; then

    echo "Running baseline evaluation on all samples..."
    echo "Dataset root: $DATASET_ROOT"
    echo "Output root:  $OUTPUT_ROOT"

    for sample_dir in "$DATASET_ROOT"/video_sample_*; do
        if [ -d "$sample_dir" ]; then
            sample_name=$(basename "$sample_dir")

            for mode_dir in "$sample_dir"/mode_*; do
                if [ -d "$mode_dir" ]; then
                    mode=$(basename "$mode_dir")
                    dd_file=$(find "$mode_dir" -maxdepth 1 -name "*.dd" | head -n 1)

                    if [ -n "$dd_file" ]; then
                        run_one_dd "$sample_name" "$mode" "$dd_file"
                    else
                        echo "No .dd file found in $mode_dir"
                    fi
                fi
            done
        fi
    done

else

    SAMPLE_DIR="$DATASET_ROOT/$SAMPLE"

    if [ ! -d "$SAMPLE_DIR" ]; then
        echo "Error: sample directory not found: $SAMPLE_DIR"
        exit 1
    fi

    echo "Running baseline evaluation on sample: $SAMPLE"

    for mode_dir in "$SAMPLE_DIR"/mode_*; do
        if [ -d "$mode_dir" ]; then
            mode=$(basename "$mode_dir")
            dd_file=$(find "$mode_dir" -maxdepth 1 -name "*.dd" | head -n 1)

            if [ -n "$dd_file" ]; then
                run_one_dd "$SAMPLE" "$mode" "$dd_file"
            else
                echo "No .dd file found in $mode_dir"
            fi
        fi
    done

fi

echo "========================================"
echo "All baseline evaluations completed."
echo "Runtime CSV saved to:"
echo "$TIME_CSV"
echo "========================================"
