"""The inverse-variance loss weights: the mean per-dimension variance of each FM's embeddings on
the first 2000 cubes of the dev split, and the weight max_j var_j / var_fm (hard-coded in train.py).

Usage: python analysis/loss_weights.py [EMBEDDINGS_DIR]   (default data/embeddings)
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from embeddings import FMS, load_embeddings  # noqa: E402

embeddings_dir = sys.argv[1] if len(sys.argv) > 1 else "data/embeddings"
_, x = load_embeddings(embeddings_dir, "dev", FMS)
variance = {fm: x[fm][:2000].flatten(1).double().var(0, unbiased=False).mean().item() for fm in FMS}
for fm in FMS:
    print(f"{fm:11s} variance {variance[fm]:.5f}  weight {max(variance.values()) / variance[fm]:.2f}")
