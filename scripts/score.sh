#!/usr/bin/env bash
# Score one embedding CSV with NeuCo-Bench (its config.yaml: K = 40 folds), on the CPU.
# Usage: bash scripts/score.sh CSV OUTPUT_DIR PHASE METHOD_NAME LABELS_DIR
# Results land in OUTPUT_DIR/PHASE/METHOD_NAME_<timestamp>/. NEUCO_DIR points to the NeuCo-Bench
# checkout patched with neuco/neuco-bench.patch (default ../NeuCo-Bench), NEUCO_PYTHON to the
# Python of its environment (default python).
set -euo pipefail
CSV=$(realpath "$1")
OUTPUT_DIR=$(realpath -m "$2")
LABELS=$(realpath "$5")
cd "${NEUCO_DIR:-../NeuCo-Bench}/benchmark"
CUDA_VISIBLE_DEVICES='' CUBLAS_WORKSPACE_CONFIG=:4096:8 "${NEUCO_PYTHON:-python}" main.py \
    --annotation_path "$LABELS" --submission_file "$CSV" --output_dir "$OUTPUT_DIR" \
    --config config.yaml --phase "$3" --method_name "$4"
