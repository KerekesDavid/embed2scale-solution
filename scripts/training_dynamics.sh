#!/usr/bin/env bash
# Training dynamics: train the fusion of all five FMs for 1200 epochs with a constant learning rate,
# score the checkpoints of epochs 0, 10, ..., 200, 250, 300, ..., 1200 with NeuCo-Bench on the
# original labels, re-probe them with replicas of the NeuCo-Bench probe, follow the probe through its
# epochs, and measure which input principal components the autoencoder reconstructs.
# Usage (from the repository root): bash scripts/training_dynamics.sh
# Then: python analysis/training_dynamics.py
set -euo pipefail
run=experiments/training_dynamics
python3 train.py "$run" --epochs 1200 --lr_milestones --save_checkpoints --seed 1337
python3 analysis/checkpoint_embeddings.py "$run"
for csv in "$run"/checkpoint_embeddings/*.csv; do
    bash scripts/score.sh "$csv" results training_dynamics "$(basename "$csv" .csv)" data/labels
done
python3 analysis/probe_variants.py --epochs 150 200 250 300 350 400 450 --labels data/labels
for task in clouds_reg biomass_mean landcover_forest; do
    python3 analysis/probe_dynamics.py --task "$task" --labels data/labels
done
python3 analysis/pc_learning.py   # needs a GPU
