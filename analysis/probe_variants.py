"""Replica of the NeuCo-Bench probe from a random and a zero start, on the checkpoint embeddings of the training dynamics run.

Usage: python analysis/probe_variants.py --epochs 150 200 [--run experiments/training_dynamics]
           [--labels $LABELS] [--output_dir results/probe_analysis]

The replica follows NeuCo-Bench: a linear layer trained with AdamW (learning rate 1e-3, batch size
64) for 20 epochs on the 40 folds, on embeddings standardized with one global mean and standard
deviation, reporting the best test R^2 of the 20 epochs. Variants: default (PyTorch's random
initialization, as NeuCo-Bench) and zero (weights initialized at zero); both share the folds and,
per fold, the initial bias. Also records the variance across samples (total_var) and the norm of
the mean (mean_offset_norm) of the standardized embeddings. Writes probe_variants_epoch_<epoch>.csv per epoch.
"""

import argparse
import os
import pathlib

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ShuffleSplit

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, nargs="+", required=True)
parser.add_argument("--run", type=pathlib.Path, default="experiments/training_dynamics")
parser.add_argument("--labels", type=pathlib.Path, default=os.environ.get("LABELS"))
parser.add_argument("--output_dir", type=pathlib.Path, default="results/probe_analysis")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

# Labels of the real regression tasks, min-max normalized as in NeuCo-Bench
labels = {}
for path in sorted(args.labels.glob("*__regr.csv")):
    task = path.stem.split("__")[0]
    if task.startswith(("random", "noise")):
        continue
    y = pd.read_csv(path).dropna().set_index("id")["label"]
    labels[task] = (y - y.min()) / (y.max() - y.min())
labeled_ids = sorted(set().union(*[set(y.index) for y in labels.values()]))

for epoch in args.epochs:
    emb = pd.read_csv(args.run / "checkpoint_embeddings" / f"checkpoint_{epoch}.csv", index_col="id")
    emb = emb.loc[emb.index.intersection(labeled_ids)]
    raw = emb.values.astype(np.float64)
    standardized = (raw - raw.mean()) / raw.std()
    pos = {i: k for k, i in enumerate(emb.index)}
    total_var = standardized.var(0).sum()
    mean_offset_norm = np.linalg.norm(standardized.mean(0))

    rows = []
    for task, y_s in labels.items():
        ids = [i for i in y_s.index if i in pos]
        idx = np.array([pos[i] for i in ids])
        t = torch.tensor(y_s[ids].values, dtype=torch.float32)
        x = torch.tensor(standardized[idx], dtype=torch.float32)
        for variant in ["default", "zero"]:
            best = []
            for fold, (tr, te) in enumerate(ShuffleSplit(n_splits=40, test_size=0.1, random_state=42).split(x)):
                torch.manual_seed(fold)
                probe = torch.nn.Linear(x.shape[1], 1)
                if variant == "zero":
                    torch.nn.init.zeros_(probe.weight)
                optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
                tr, te = torch.tensor(tr), torch.tensor(te)
                history = []
                for _ in range(20):
                    for batch in tr[torch.randperm(len(tr))].split(64):
                        loss = ((probe(x[batch]).view(-1) - t[batch]) ** 2).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    with torch.no_grad():
                        p = probe(x[te]).view(-1)
                    history.append((1 - ((t[te] - p) ** 2).sum() / ((t[te] - t[te].mean()) ** 2).sum()).item())
                best.append(max(history))
            best = np.array(best)
            rows.append(dict(epoch=epoch, task=task, variant=variant, n=len(ids),
                             mean=best.mean(), std=best.std(), q=best.mean() / (0.02 + best.std()) * 2,
                             total_var=total_var, mean_offset_norm=mean_offset_norm))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(args.output_dir / f"probe_variants_epoch_{epoch}.csv", index=False)
