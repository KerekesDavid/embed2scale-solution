"""Copy the SSL4EO-S12-downstream labels and add two tasks with labels drawn independently of the
data, on the samples of random_reg: noise_reg (standard normal) and noise_cls (balanced binary).

Usage: python neuco/make_noise_labels.py LABELS_DIR OUTPUT_DIR
(The original random_reg and random_cls tasks are derived from the clouds_reg labels.)
"""

import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
for path in source.glob("*.csv"):
    shutil.copy(path, target / path.name)

rng = np.random.default_rng(0)
labels = pd.read_csv(source / "random_reg__regr.csv")
labels["label"] = rng.standard_normal(len(labels))
labels.to_csv(target / "noise_reg__regr.csv", index=False)
labels["label"] = rng.integers(0, 2, len(labels))
labels.to_csv(target / "noise_cls__cls.csv", index=False)
print(f"Wrote {target}, with noise tasks on {len(labels)} samples")
