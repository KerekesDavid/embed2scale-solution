#!/usr/bin/env bash
# Table II and the ablation heatmap: train every row of scripts/ablation_rows.txt (<name> <train.py
# arguments>) 16 times with random seeds, and score each run with NeuCo-Bench on the labels with noise tasks.
# Usage (from the repository root): bash scripts/ablation.sh
# Then: python analysis/ablation.py, python analysis/attribution.py
set -euo pipefail
while read -r name args; do
    for i in $(seq 0 15); do
        run=experiments/ablation/${name}_run$i
        python3 train.py "$run" $args
        bash scripts/score.sh "$run/checkpoint_best.csv" results ablation "$(basename "$run")" data/labels_with_noise
    done
done < scripts/ablation_rows.txt
