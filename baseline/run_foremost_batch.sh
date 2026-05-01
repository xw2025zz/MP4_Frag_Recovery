#!/bin/bash

# ===== Parameter Check =====
if [ $# -lt 1 ]; then
    echo "Usage: $0 <dataset_root>"
    echo "Example: $0 /root/mp4_frag_recovery/dataset"
    exit 1
fi

DATASET_ROOT="$1"

CONF="/root/mp4_frag_recovery/my_foremost.conf"
OUTPUT_BASE="/root/mp4_frag_recovery/baseline_outputs"
CSV_FILE="${OUTPUT_BASE}/foremost_global_summary.csv"

mkdir -p "$OUTPUT_BASE"

echo "=== Foremost Batch Test ==="
echo "Dataset root: $DATASET_ROOT"
echo "CSV output  : $CSV_FILE"

# ===== Initial CSV（add runtime）=====
echo "sample,mode,recovered_count,valid_mp4_count,decodable_video_count,decodable_ratio,runtime_s" > "$CSV_FILE"

# ===== Loop sample =====
for SAMPLE_PATH in ${DATASET_ROOT}/video_sample_*
do
    if [ ! -d "$SAMPLE_PATH" ]; then
        continue
    fi

    SAMPLE_NAME=$(basename "$SAMPLE_PATH")
    echo ""
    echo "===== Processing $SAMPLE_NAME ====="

    SAMPLE_OUTPUT="${OUTPUT_BASE}/${SAMPLE_NAME}"
    mkdir -p "$SAMPLE_OUTPUT"

    # ===== each mode =====
    for MODE in mode_A mode_B mode_C mode_D mode_E
    do
        echo ""
        echo ">>> $SAMPLE_NAME - $MODE"

        INPUT_FILE=$(ls ${SAMPLE_PATH}/${MODE}/*.dd 2>/dev/null)

        if [ -z "$INPUT_FILE" ]; then
            echo "!!! No .dd file"
            echo "${SAMPLE_NAME},${MODE},0,0,0,0.0000,0.000" >> "$CSV_FILE"
            continue
        fi

        OUT_DIR="${SAMPLE_OUTPUT}/${MODE}"
        rm -rf "$OUT_DIR"
        mkdir -p "$OUT_DIR"

        # ===== start time =====
        start_time=$(date +%s.%N)

        # ===== Foremost =====
        foremost -c "$CONF" \
                 -i "$INPUT_FILE" \
                 -o "$OUT_DIR"

        # ===== end time =====
        end_time=$(date +%s.%N)

        runtime=$(python - <<EOF
start = float("$start_time")
end = float("$end_time")
print(round(end - start, 3))
EOF
)

        # ===== Statistic =====
        mapfile -t MP4_FILES < <(find "$OUT_DIR" -type f -name "*.mp4" 2>/dev/null)

        RECOVERED_COUNT=${#MP4_FILES[@]}
        VALID_MP4_COUNT=0
        DECODABLE_VIDEO_COUNT=0

        for FILE in "${MP4_FILES[@]}"
        do
            if ffprobe -v error -print_format json -show_format -show_streams "$FILE" > /tmp/ffprobe_result.json 2>/dev/null; then
                VALID_MP4_COUNT=$((VALID_MP4_COUNT + 1))

                if grep -q '"codec_type"[[:space:]]*:[[:space:]]*"video"' /tmp/ffprobe_result.json; then
                    DECODABLE_VIDEO_COUNT=$((DECODABLE_VIDEO_COUNT + 1))
                fi
            fi
        done

        # ===== ratio =====
        if [ "$RECOVERED_COUNT" -gt 0 ]; then
            DECODABLE_RATIO=$(awk "BEGIN {printf \"%.4f\", ${DECODABLE_VIDEO_COUNT}/${RECOVERED_COUNT}}")
        else
            DECODABLE_RATIO="0.0000"
        fi

        # ===== write CSV（add runtime）=====
        echo "${SAMPLE_NAME},${MODE},${RECOVERED_COUNT},${VALID_MP4_COUNT},${DECODABLE_VIDEO_COUNT},${DECODABLE_RATIO},${runtime}" >> "$CSV_FILE"

        echo "    recovered_count      = $RECOVERED_COUNT"
        echo "    valid_mp4_count      = $VALID_MP4_COUNT"
        echo "    decodable_video_count= $DECODABLE_VIDEO_COUNT"
        echo "    decodable_ratio      = $DECODABLE_RATIO"
        echo "    runtime              = ${runtime}s"
    done
done

rm -f /tmp/ffprobe_result.json

echo ""
echo "=== Final CSV ==="
cat "$CSV_FILE"

echo ""
echo "=== Batch Completed ==="
