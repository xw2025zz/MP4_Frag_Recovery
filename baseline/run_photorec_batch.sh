#!/bin/bash

# ===== Path =====
if [ $# -lt 1 ]; then
    echo "Usage: $0 <dataset_root>"
    echo "Example: $0 /root/mp4_frag_recovery/dataset"
    exit 1
fi

DATASET_ROOT="$1"
OUTPUT_BASE="/root/mp4_frag_recovery/baseline_outputs"
CSV_FILE="${OUTPUT_BASE}/photorec_global_summary.csv"

mkdir -p "$OUTPUT_BASE"

echo "=== PhotoRec Batch Baseline Test ==="
echo "Dataset root: $DATASET_ROOT"
echo "Output base : $OUTPUT_BASE"
echo "CSV output  : $CSV_FILE"

# ===== Inital CSV =====
echo "sample,mode,recovered_count,valid_mp4_count,decodable_video_count,decodable_ratio,runtime_s,status" > "$CSV_FILE"

# ===== Loop sample =====
for DATASET in "$DATASET_ROOT"/video_sample_*
do
    [ -d "$DATASET" ] || continue

    SAMPLE_NAME=$(basename "$DATASET")

    echo ""
    echo "===== Processing $SAMPLE_NAME ====="
    echo "Dataset: $DATASET"
    echo "Output : $OUTPUT_BASE/$SAMPLE_NAME"

    # ===== Workflow =====
    for MODE in mode_A mode_B mode_C mode_D mode_E
    do
        echo ""
        echo ">>> Processing $SAMPLE_NAME / $MODE"

        MODE_DIR="$DATASET/$MODE"

        if [ ! -d "$MODE_DIR" ]; then
            echo "!!! Missing directory: $MODE_DIR"
            echo "${SAMPLE_NAME},${MODE},0,0,0,0.0000,0.000,missing_dir" >> "$CSV_FILE"
            continue
        fi

        shopt -s nullglob
        DD_FILES=("$MODE_DIR"/*.dd)
        shopt -u nullglob

        if [ ${#DD_FILES[@]} -eq 0 ]; then
            echo "!!! No .dd files found in $MODE_DIR"
            echo "${SAMPLE_NAME},${MODE},0,0,0,0.0000,0.000,no_dd_file" >> "$CSV_FILE"
            continue
        fi

        for INPUT_FILE in "${DD_FILES[@]}"
        do
            OUTPUT="$OUTPUT_BASE/${SAMPLE_NAME}/${MODE}/photorec"
            rm -rf "$OUTPUT"
            mkdir -p "$OUTPUT"

            echo "Processing $INPUT_FILE"
            echo "Output -> $OUTPUT"

            # ===== Start Time=====
            start_time=$(date +%s.%N)

            photorec /log \
                /d "$OUTPUT" \
                /cmd "$INPUT_FILE" \
                partition_none,options,search

            status_code=$?

            # ===== End Time =====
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

            # ===== 统计 PhotoRec 恢复出的 mp4 / mov 文件 =====
            echo "DEBUG: scanning directory -> $OUTPUT_BASE/${SAMPLE_NAME}/${MODE}"
            ls -d "$OUTPUT_BASE/${SAMPLE_NAME}/${MODE}"/photorec.* 2>/dev/null
            #mapfile -t VIDEO_FILES < <(find "$OUTPUT" -type f \( -name "*.mp4" -o -name "*.mov" \) 2>/dev/null)
            mapfile -t VIDEO_FILES < <( find "$OUTPUT_BASE/${SAMPLE_NAME}/${MODE}"/photorec.* -type f \( -iname "*.mp4" -o -iname "*.mov" \) 2>/dev/null)

            RECOVERED_COUNT=${#VIDEO_FILES[@]}
            VALID_MP4_COUNT=0
            DECODABLE_VIDEO_COUNT=0

            for FILE in "${VIDEO_FILES[@]}"
            do
                if ffprobe -v error -print_format json -show_format -show_streams "$FILE" > /tmp/ffprobe_photorec_result.json 2>/dev/null; then
                    VALID_MP4_COUNT=$((VALID_MP4_COUNT + 1))

                    if grep -q '"codec_type"[[:space:]]*:[[:space:]]*"video"' /tmp/ffprobe_photorec_result.json; then
                        DECODABLE_VIDEO_COUNT=$((DECODABLE_VIDEO_COUNT + 1))
                    fi
                fi
            done

            if [ "$RECOVERED_COUNT" -gt 0 ]; then
                DECODABLE_RATIO=$(awk "BEGIN {printf \"%.4f\", ${DECODABLE_VIDEO_COUNT}/${RECOVERED_COUNT}}")
            else
                DECODABLE_RATIO="0.0000"
            fi

            echo "${SAMPLE_NAME},${MODE},${RECOVERED_COUNT},${VALID_MP4_COUNT},${DECODABLE_VIDEO_COUNT},${DECODABLE_RATIO},${runtime},${status}" >> "$CSV_FILE"

            echo "    recovered_count      = $RECOVERED_COUNT"
            echo "    valid_mp4_count      = $VALID_MP4_COUNT"
            echo "    decodable_video_count= $DECODABLE_VIDEO_COUNT"
            echo "    decodable_ratio      = $DECODABLE_RATIO"
            echo "    runtime              = ${runtime}s"
            echo "    status               = $status"
        done
    done
done

rm -f /tmp/ffprobe_photorec_result.json

echo ""
echo "=== Final CSV ==="
cat "$CSV_FILE"

echo ""
echo "=== PhotoRec Batch Completed ==="
