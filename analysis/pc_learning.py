"""Which principal components of the input the autoencoder reconstructs, over training.

Usage: python analysis/pc_learning.py [--run experiments/training_dynamics]
           [--output_dir results/probe_analysis]

Computes the principal components of the concatenated FM embeddings of the training (dev) set, in
the metric of the loss (every FM block scaled by sqrt(w_fm / n_fm)), and for every saved checkpoint
the fraction of the variance along log-spaced bins of components that is reconstructed, on the
training and the validation (eval) set. Writes pc_learning.csv. Runs on a GPU.
"""

import argparse
import json
import pathlib
import sys

import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from embeddings import load_embeddings  # noqa: E402
from model import Autoencoder, Encoder  # noqa: E402
from train import VARIANCE  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=pathlib.Path, default="experiments/training_dynamics")
parser.add_argument("--output_dir", type=pathlib.Path, default="results/probe_analysis")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
EDGES = [0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 5148]
BINS = [f"{a + 1}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])]

run = args.run
epochs = sorted(int(p.stem.split("_")[1]) for p in run.glob("checkpoint_*.pth") if p.stem.split("_")[1].isdigit() and not p.stem.endswith("final"))
config = json.loads((run / "config.json").read_text())
_, x_dev = load_embeddings(config["embeddings_dir"], "dev", config["sources"])
_, x_eval = load_embeddings(config["embeddings_dir"], "eval", config["sources"])
fms = list(x_dev)
sizes = [v[0].numel() for v in x_dev.values()]
weights = {fm: max(VARIANCE.values()) / VARIANCE[fm] for fm in fms}
scale = torch.cat([torch.full((n,), (weights[fm] / n) ** 0.5) for fm, n in zip(fms, sizes)]).to(device)
flat = {
    "dev": torch.cat([v.flatten(1) for v in x_dev.values()], 1).to(device),
    "eval": torch.cat([v.flatten(1) for v in x_eval.values()], 1).to(device),
}

# Principal components of the scaled training inputs, via the Gram matrix of the samples
mean = (flat["dev"] * scale).mean(0)
centered = (flat["dev"] * scale - mean).double()
eigenvalues, u = torch.linalg.eigh(centered @ centered.T)
eigenvalues, u = eigenvalues.flip(0)[:-1], u.flip(1)[:, :-1]  # drop the null direction of the centering
pcs = (centered.T @ u / eigenvalues.sqrt()).float()  # (input_dim, n_dev - 1), orthonormal columns
del centered, u
variance = {}
for split, x in flat.items():
    projection = (x * scale - mean) @ pcs
    variance[split] = [(projection[:, a:b] ** 2).sum(1).mean().item() for a, b in zip(EDGES[:-1], EDGES[1:])]
    del projection

# Reconstructed fraction of the variance per bin, for every checkpoint
rows = []
model = Autoencoder(Encoder(sum(sizes))).to(device).eval()
for epoch in epochs:
    state = torch.load(run / f"checkpoint_{epoch}.pth", map_location=device, weights_only=True)
    model.load_state_dict({k: v for k, v in state.items() if "input_norm" not in k})  # older checkpoints alias net.0
    for split, x_all in flat.items():
        error = torch.zeros(len(BINS), device=device)
        for i in range(0, len(x_all), 256):
            x = x_all[i : i + 256]
            with torch.no_grad():
                parts = {fm: part.reshape(len(x), *x_dev[fm].shape[1:]) for fm, part in zip(fms, x.split(sizes, 1))}
                reconstruction = model(parts)
                residual = ((torch.cat([reconstruction[fm].flatten(1) for fm in fms], 1) - x) * scale) @ pcs
            error += torch.stack([(residual[:, a:b] ** 2).sum() for a, b in zip(EDGES[:-1], EDGES[1:])])
        error = error.cpu().numpy() / len(x_all)
        for name, e, v in zip(BINS, error, variance[split]):
            rows.append(dict(epoch=epoch, split=split, bin=name, err=e, var=v, explained=1 - e / v))
    print(epoch, flush=True)
pd.DataFrame(rows).to_csv(args.output_dir / "pc_learning.csv", index=False)
