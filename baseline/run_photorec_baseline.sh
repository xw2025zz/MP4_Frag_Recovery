#!/bin/bash

# ===== Path =====
if [ $# -lt 1 ]; then
    echo "Usage: $0 <dataset_path>"
    echo "Example: $0 /root/mp4_frag_recovery/dataset/video_sample_09"
    exit 1
fi

DATASET="$1"
OUTPUT_BASE=/root/mp4_frag_recovery/baseline_outputs

SAMPLE_NAME=$(basename "$DATASET")

echo "=== PhotoRec Baseline Test ==="
echo "Dataset: $DATASET"
echo "Output : $OUTPUT_BASE/$SAMPLE_NAME"

# ===== Workflow =====
for MODE in mode_A mode_B mode_C mode_D mode_E
do
    echo ""
    echo ">>> Processing $MODE"

    for INPUT_FILE in "$DATASET/$MODE"/*.dd
    do
        [ -e "$INPUT_FILE" ] || continue

        OUTPUT="$OUTPUT_BASE/${SAMPLE_NAME}/${MODE}/photorec"
        mkdir -p "$OUTPUT"

        echo "Processing $INPUT_FILE"
        echo "Output → $OUTPUT"

        photorec /log \
        /d "$OUTPUT" \
        /cmd "$INPUT_FILE" \
        partition_none,options,search

    done
done
