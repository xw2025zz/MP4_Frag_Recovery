#!/bin/bash

# ===== Argument Check =====
if [ $# -lt 1 ]; then
    echo "Usage: $0 <dataset_path>"
    echo "Example: $0 /root/mp4_frag_recovery/dataset/video_sample_09"
    exit 1
fi

DATASET="$1"

CONF="/root/mp4_frag_recovery/my_foremost.conf"
OUTPUT_BASE="/root/mp4_frag_recovery/baseline_outputs"

SAMPLE_NAME=$(basename "$DATASET")
OUTPUT="${OUTPUT_BASE}/${SAMPLE_NAME}"
CSV_FILE="${OUTPUT}/foremost_summary.csv"

echo "=== Foremost Baseline Test ==="
echo "Dataset: $DATASET"
echo "Output : $OUTPUT"
echo "CSV    : $CSV_FILE"

mkdir -p "$OUTPUT"

# ===== Initialize CSV =====
echo "sample,mode,recovered_count,valid_mp4_count,decodable_video_count,decodable_ratio" > "$CSV_FILE"

# ===== Main Processing Loop =====
for MODE in mode_A mode_B mode_C mode_D mode_E
do
    echo ""
    echo ">>> Processing $MODE"

    INPUT_FILE=$(ls ${DATASET}/${MODE}/*.dd 2>/dev/null)

    if [ -z "$INPUT_FILE" ]; then
        echo "!!! No .dd file found in ${DATASET}/${MODE}"
        echo "${SAMPLE_NAME},${MODE},0,0,0,0.0000" >> "$CSV_FILE"
        continue
    fi

    OUT_DIR="${OUTPUT}/${MODE}"
    rm -rf "$OUT_DIR"
    mkdir -p "$OUT_DIR"

    foremost -c "$CONF" \
             -i "$INPUT_FILE" \
             -o "$OUT_DIR"

    # ===== Count recovered MP4 files =====
    mapfile -t MP4_FILES < <(find "$OUT_DIR" -type f -name "*.mp4" 2>/dev/null)

    RECOVERED_COUNT=${#MP4_FILES[@]}
    VALID_MP4_COUNT=0
    DECODABLE_VIDEO_COUNT=0

    # ===== ffprobe validation =====
    for FILE in "${MP4_FILES[@]}"
    do
        # Check whether ffprobe can parse the file at all
        if ffprobe -v error -print_format json -show_format -show_streams "$FILE" > /tmp/ffprobe_result.json 2>/dev/null; then
            VALID_MP4_COUNT=$((VALID_MP4_COUNT + 1))

            # Check whether at least one video stream exists
            if grep -q '"codec_type"[[:space:]]*:[[:space:]]*"video"' /tmp/ffprobe_result.json; then
                DECODABLE_VIDEO_COUNT=$((DECODABLE_VIDEO_COUNT + 1))
            fi
        fi
    done

    # ===== Compute decodable ratio =====
    if [ "$RECOVERED_COUNT" -gt 0 ]; then
        DECODABLE_RATIO=$(awk "BEGIN {printf \"%.4f\", ${DECODABLE_VIDEO_COUNT}/${RECOVERED_COUNT}}")
    else
        DECODABLE_RATIO="0.0000"
    fi

    # ===== Write CSV row =====
    echo "${SAMPLE_NAME},${MODE},${RECOVERED_COUNT},${VALID_MP4_COUNT},${DECODABLE_VIDEO_COUNT},${DECODABLE_RATIO}" >> "$CSV_FILE"

    echo ">>> Completed $MODE"
    echo "    recovered_count      = $RECOVERED_COUNT"
    echo "    valid_mp4_count      = $VALID_MP4_COUNT"
    echo "    decodable_video_count= $DECODABLE_VIDEO_COUNT"
    echo "    decodable_ratio      = $DECODABLE_RATIO"
done

rm -f /tmp/ffprobe_result.json

echo ""
echo "=== CSV Summary ==="
cat "$CSV_FILE"

echo ""
echo "=== All Tasks Completed ==="
