#!/bin/bash

MODES=(mode_A mode_B mode_C mode_D mode_E)

shopt -s nullglob

for sample_path in dataset/video_sample_*; do
    sample=$(basename "$sample_path")

    for mode in "${MODES[@]}"; do
        rebuilt_dir="output/${sample}/${mode}"
        result_json="${rebuilt_dir}/recovery_result.json"

        rebuilt_files=("${rebuilt_dir}"/*.mp4)
        rebuilt_file="${rebuilt_files[0]}"

        if [[ -f "$rebuilt_file" && -f "$result_json" ]]; then
            echo "Evaluating $sample $mode ..."
            python evaluation/evaluator.py \
                --sample-dir "dataset/$sample" \
                --mode "$mode" \
                --rebuilt "$rebuilt_file" \
                --result-json "$result_json" \
                --csv evaluation/evaluation_results.csv
        else
            echo "Missing files for $sample/$mode"
        fi
    done
done
