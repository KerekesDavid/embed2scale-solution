#!/usr/bin/env bash
# Embed the dev and eval splits of SSL4EO-S12-downstream with the five foundation models.
# Usage (from this directory): bash generate_embeddings.sh [DATA_DIR [OUTPUT_DIR]]
set -euo pipefail
DATA=${1:-../data/SSL4EO-S12-downstream}
OUT=${2:-../data/embeddings}

for split in dev eval; do
    python3 embed_copernicus.py "$DATA/data_$split/" "$OUT/copernicus-fm/copernicusfm_concat_temporal_raw_4x768_$split.npz"
    python3 embed_dofa.py "$DATA/data_$split/" "$OUT/dofa/dofa_temporal_raw_4x1536_$split.npz"
    python3 embed_croma.py "$DATA/data_$split/" "$OUT/croma-$split-embeddings/embeddings"
    python3 embed_prithvi.py "$DATA/data_$split/" "$OUT/prithvi2/prithvi2_600M_1x2560_$split.npz"
    python3 embed_scale_mae.py "$DATA/data_$split/" "$OUT/scalemae/scalemae_vitlarge_temporal_data_${split}_4x2048.npz"
done
