"""Inside the NeuCo-Bench probe: train and test R^2 per probe epoch, from a random and a zero start.

Usage: python analysis/probe_dynamics.py --task clouds_reg [--epochs 150 450]
           [--probe_epochs 40] [--run experiments/training_dynamics] [--labels $LABELS]
           [--output_dir results/probe_analysis]

For every fold, trains the NeuCo-Bench probe replica (see probe_variants.py) twice with identical
batches: from PyTorch's default random initialization and from zero weights (with the same random
bias). After every probe epoch, records the train and test R^2 of both and the mean squared
difference of their predictions relative to the label variance (start_effect_train/test).
Writes probe_dynamics_<task>.csv.
"""

import argparse
import os
import pathlib

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ShuffleSplit

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--epochs", type=int, nargs="+", default=[150, 450])
parser.add_argument("--probe_epochs", type=int, default=40)
parser.add_argument("--run", type=pathlib.Path, default="experiments/training_dynamics")
parser.add_argument("--labels", type=pathlib.Path, default=os.environ.get("LABELS"))
parser.add_argument("--output_dir", type=pathlib.Path, default="results/probe_analysis")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))

# All labeled ids (for the global standardization, as NeuCo-Bench) and the labels of the task
labeled_ids = set()
for path in args.labels.glob("*__regr.csv"):
    if not path.stem.startswith("random"):
        labeled_ids |= set(pd.read_csv(path).dropna()["id"])
y_s = pd.read_csv(args.labels / f"{args.task}__regr.csv").dropna().set_index("id")["label"]
y_s = (y_s - y_s.min()) / (y_s.max() - y_s.min())


def r2(t, p):
    return (1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()).item()


rows = []
for epoch in args.epochs:
    emb = pd.read_csv(args.run / "checkpoint_embeddings" / f"checkpoint_{epoch}.csv", index_col="id")
    emb = emb.loc[emb.index.intersection(sorted(labeled_ids))]
    raw = emb.values.astype(np.float64)
    x_all = (raw - raw.mean()) / raw.std()
    pos = {i: k for k, i in enumerate(emb.index)}
    ids = [i for i in y_s.index if i in pos]
    x = torch.tensor(x_all[[pos[i] for i in ids]], dtype=torch.float32)
    t = torch.tensor(y_s[ids].values, dtype=torch.float32)

    for fold, (tr, te) in enumerate(ShuffleSplit(n_splits=40, test_size=0.1, random_state=42).split(x)):
        tr, te = torch.tensor(tr), torch.tensor(te)
        generator = torch.Generator().manual_seed(1000 + fold)
        orders = [tr[torch.randperm(len(tr), generator=generator)] for _ in range(args.probe_epochs)]
        torch.manual_seed(fold)
        probes = {"random": torch.nn.Linear(x.shape[1], 1), "zero": torch.nn.Linear(x.shape[1], 1)}
        probes["zero"].load_state_dict(probes["random"].state_dict())
        torch.nn.init.zeros_(probes["zero"].weight)
        optimizers = {k: torch.optim.AdamW(p.parameters(), lr=1e-3) for k, p in probes.items()}
        var_tr, var_te = t[tr].var().item(), t[te].var().item()
        for probe_epoch in range(args.probe_epochs + 1):
            if probe_epoch > 0:
                for k, probe in probes.items():
                    for batch in orders[probe_epoch - 1].split(64):
                        loss = ((probe(x[batch]).view(-1) - t[batch]) ** 2).mean()
                        optimizers[k].zero_grad()
                        loss.backward()
                        optimizers[k].step()
            with torch.no_grad():
                pred = {k: p(x).view(-1) for k, p in probes.items()}
            rows.append(dict(
                task=args.task, checkpoint=epoch, fold=fold, epoch=probe_epoch,
                train_r2_random=r2(t[tr], pred["random"][tr]), test_r2_random=r2(t[te], pred["random"][te]),
                train_r2_zero=r2(t[tr], pred["zero"][tr]), test_r2_zero=r2(t[te], pred["zero"][te]),
                start_effect_train=((pred["random"][tr] - pred["zero"][tr]) ** 2).mean().item() / var_tr,
                start_effect_test=((pred["random"][te] - pred["zero"][te]) ** 2).mean().item() / var_te,
            ))
    print(f"{args.task}: encoder epoch {epoch} done", flush=True)
pd.DataFrame(rows).to_csv(args.output_dir / f"probe_dynamics_{args.task}.csv", index=False)
