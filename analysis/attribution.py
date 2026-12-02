"""Attribution of the NeuCo-Bench probe predictions to the FM embeddings, for the fusion of all five
FMs (the attribution and task correlation figures).

Usage: python analysis/attribution.py [--experiments experiments/ablation]
           [--results results/ablation] [--labels data/labels_with_noise]
           [--embeddings_dir data/embeddings] [--output_dir results]

For every run of the "All" row and every task, on the labelled eval samples of the task:
  * gradient x (input - mean input) of the mean fold probe, through the probe, NeuCo-Bench's
    standardisation and our encoder, summed per FM (and its split-half reliability: the
    correlation of the attributions of the even and of the odd fold probes)
  * mean occlusion: the drop of the task score when one FM's input is replaced by its mean
  * the mean input gradient, scaled by the input SD, for the correlation between tasks
Results are averaged over the runs. Needs the per-fold probes that neuco/neuco-bench.patch saves.
Writes attribution_summary.csv, attribution_scores.csv, attribution.png and task_correlation.png.
"""

import argparse
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from embeddings import FMS, load_embeddings  # noqa: E402
from model import Encoder  # noqa: E402

# Plot order and names of the FMs
FM_NAMES = {"copernicus": "Copernicus-FM", "croma": "CROMA", "dofa": "DOFA", "prithvi": "Prithvi-EO-2.0", "scalemae": "Scale-MAE"}
NULL_TASKS = ["noise_cls", "noise_reg"]  # labels independent of the data, plotted last
SKIP_TASKS = ["random_cls", "random_reg"]  # derived from the clouds_reg labels

parser = argparse.ArgumentParser()
parser.add_argument("--experiments", type=pathlib.Path, default="experiments/ablation")
parser.add_argument("--results", type=pathlib.Path, default="results/ablation")
parser.add_argument("--labels", type=pathlib.Path, default="data/labels_with_noise")
parser.add_argument("--embeddings_dir", type=pathlib.Path, default="data/embeddings")
parser.add_argument("--output_dir", type=pathlib.Path, default="results")
parser.add_argument("--batch_size", type=int, default=512)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "savefig.dpi": 400})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode(encoder, x):
    n = len(next(iter(x.values())))
    batches = [{k: v[i : i + args.batch_size].to(device) for k, v in x.items()} for i in range(0, n, args.batch_size)]
    return torch.cat([encoder(batch).cpu() for batch in batches])


def attributions(encoder, x, x_mean, idx, w, mu, sigma):
    """Mean |gradient x (input - mean input)| and mean gradient of the probe w, per FM input."""
    gradients = {k: [] for k in x}
    for i in range(0, len(idx), args.batch_size):
        batch = {k: v[idx[i : i + args.batch_size]].to(device).requires_grad_() for k, v in x.items()}
        prediction = (((encoder(batch) - mu) / sigma) @ w.to(device)).sum()
        for k, g in zip(batch, torch.autograd.grad(prediction, list(batch.values()))):
            gradients[k].append(g.cpu())
    out = {}
    for k, g in gradients.items():
        g = torch.cat(g)
        out[k] = {"mean_abs_attr": ((x[k][idx] - x_mean[k]) * g).abs().mean(0).numpy(), "mean_grad": g.mean(0).numpy()}
    return out


def score(prediction, y, kind):
    """Binary F1 on logits for classification, R^2 for regression, as in NeuCo-Bench."""
    if kind == "cls":
        p, t = prediction > 0, y > 0.5
        return float(2 * (p & t).sum() / max(p.sum() + t.sum(), 1))
    return float(1 - ((prediction - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def heatmap(fig, ax, data, rows, cols, center, label, fmt, separator, limit=None, cax=None):
    """Annotated heatmap in the style of the ablation heatmap, white line before the null tasks."""
    limit = limit or np.nanmax(np.abs(data - center))
    image = ax.imshow(data, vmin=center - limit, vmax=center + limit, cmap="coolwarm")
    colorbar = fig.colorbar(image, ax=ax, cax=cax, fraction=0.046, pad=0.04)
    colorbar.ax.set_ylabel(label, rotation=-90, va="bottom")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    for (i, j), v in np.ndenumerate(data):
        if not np.isnan(v):
            color = "w" if abs(v - center) > 0.66 * limit else "black"
            ax.text(j, i, fmt(v), ha="center", va="center", color=color, size=5.5)
    ax.spines[:].set_visible(False)
    ax.set_xticks([separator - 0.5], minor=True)
    ax.grid(which="minor", color="w", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)


# The runs of the "All" row, each with its latest NeuCo-Bench result
benchmark_runs = sorted(d for d in args.results.iterdir() if (d / "results_summary.json").exists())
runs = []
for experiment in sorted(args.experiments.iterdir()):
    config = json.loads((experiment / "config.json").read_text())
    benchmark = [d for d in benchmark_runs if re.fullmatch(rf"{re.escape(experiment.name)}_\d{{8}}_\d{{6}}", d.name)]
    if set(config["sources"]) == set(FMS) and config["dropout"] == 0.1 and benchmark:
        runs.append((experiment, benchmark[-1]))
print(f"{len(runs)} runs")

# Inputs, in the encoder's input order, and the labels of every task, min-max normalised like
# NeuCo-Bench does
ids, x = load_embeddings(args.embeddings_dir, "eval", FMS)
x_mean = {k: v.mean(0, keepdim=True) for k, v in x.items()}
x_std = {k: v.std(0).numpy() for k, v in x.items()}
index = {cube: i for i, cube in enumerate(ids)}
labels = {}
for f in sorted(args.labels.glob("*.csv")):
    task, kind = f.stem.split("__", 1)
    df = pd.read_csv(f, usecols=["id", "label"]).dropna()
    df["id"] = df["id"].str.replace(".zarr.zip", "", regex=False)
    df = df[df["id"].isin(index)]
    y = (df["label"] - df["label"].min()) / (df["label"].max() - df["label"].min())
    labels[task] = (kind, torch.tensor([index[i] for i in df["id"]]), torch.tensor(y.values, dtype=torch.float32))

# Attribution, occlusion and gradients of every run and task
results = []
for experiment, benchmark in runs:
    encoder = Encoder(sum(v[0].numel() for v in x.values()))
    state = torch.load(experiment / "checkpoint_best.pth", map_location="cpu", weights_only=True)
    encoder.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.net.")})
    encoder = encoder.to(device).eval()
    # NeuCo-Bench standardises the embeddings with a single scalar mean and SD
    with torch.no_grad():
        z = encode(encoder, x)
    mu, sigma = z.mean().item(), z.std(unbiased=False).item()

    result = {}
    for task_dir in tqdm(sorted(d for d in benchmark.iterdir() if d.name in labels), desc=experiment.name):
        kind, idx, y = labels[task_dir.name]
        # The linear probes of all folds; their mean is the probe of the fold ensemble
        probes = sorted(task_dir.glob("model_*.pth"), key=lambda p: int(p.stem[6:]))
        probes = [torch.load(p, map_location="cpu", weights_only=True) for p in probes]
        W = torch.stack([p["linear.weight"].reshape(-1) for p in probes])
        b = torch.stack([p["linear.bias"].reshape(()) for p in probes])

        halves = [attributions(encoder, x, x_mean, idx, W[s::2].mean(0), mu, sigma) for s in (0, 1)]
        even, odd = [np.concatenate([h[k]["mean_abs_attr"].ravel() for k in x]) for h in halves]

        predictions = {}
        for occluded in [None] + list(x):
            inputs = {k: (x_mean[k] if k == occluded else v[idx]).expand(len(idx), *v.shape[1:]) for k, v in x.items()}
            with torch.no_grad():
                predictions[occluded] = ((encode(encoder, inputs) - mu) / sigma) @ W.mean(0) + b.mean()
        full = score(predictions[None], y, kind)
        result[task_dir.name] = {
            "score": full,
            "split_half_r": float(np.corrcoef(even, odd)[0, 1]),
            "occlusion": {k: full - score(predictions[k], y, kind) for k in x},
            "fm": attributions(encoder, x, x_mean, idx, W.mean(0), mu, sigma),
        }
    results.append(result)

# Tasks in alphabetical order, the null tasks last
common = set.intersection(*(set(r) for r in results)) - set(SKIP_TASKS)
tasks = sorted(common - set(NULL_TASKS))
n_tasks = len(tasks)
tasks += [t for t in NULL_TASKS if t in common]
fms = list(FM_NAMES)

# (run, metric, task, FM): share of the total |attribution|, and the occlusion score drop
tables = []
for r in results:
    total = np.array([[r[t]["fm"][fm]["mean_abs_attr"].sum() for fm in fms] for t in tasks])
    occlusion = np.array([[r[t]["occlusion"][fm] for fm in fms] for t in tasks])
    tables.append([total / total.sum(1, keepdims=True), occlusion])
tables = np.array(tables)
mean = tables.mean(0)
summary = pd.DataFrame(
    {"mean": mean.ravel(), "std": tables.std(0).ravel()},
    index=pd.MultiIndex.from_product([["share_total", "occlusion"], tasks, fms], names=["metric", "task", "fm"]),
)
summary.to_csv(args.output_dir / "attribution_summary.csv")
scores = pd.DataFrame(
    [[np.mean([r[t][k] for r in results]) for k in ["score", "split_half_r"]] for t in tasks],
    index=tasks, columns=["score", "split_half_r"],
)
scores.to_csv(args.output_dir / "attribution_scores.csv")
print(scores.round(3).to_string())

# Figure: attribution share (top) and occlusion (bottom), tasks as columns
names = [FM_NAMES[fm] for fm in fms]
fig, axes = plt.subplots(2, 1, figsize=(3.5, 1.4 + 0.42 * len(fms)), sharex=True)
heatmap(fig, axes[0], 100 * mean[0].T, names, tasks, 100 / len(fms), "Share (%)", "{:.0f}".format, n_tasks)
axes[0].set_title("Gradient × input attribution")
heatmap(fig, axes[1], 100 * mean[1].T, names, tasks, 0, "Score drop (pp)", "{:.0f}".format, n_tasks)
axes[1].set_title("Mean occlusion")
axes[0].tick_params(bottom=False, labelbottom=False)
fig.tight_layout(h_pad=0.4)
fig.savefig(args.output_dir / "attribution.png")
plt.close(fig)

# Figure: lower triangle of the correlation between tasks of the mean input gradients, each input
# scaled by its SD, averaged over the runs
correlations = []
for r in results:
    vectors = [np.concatenate([(v["mean_grad"] * x_std[k]).ravel() for k, v in r[t]["fm"].items()]) for t in tasks]
    correlations.append(np.corrcoef(vectors))
correlation = np.mean(correlations, axis=0)
correlation[np.triu_indices(len(tasks))] = np.nan
fig, ax = plt.subplots(figsize=(3.5, 3.3))
cax = ax.inset_axes([0.75, 0.5, 0.04, 0.45])  # in the empty upper triangle
heatmap(
    fig, ax, correlation[1:, :-1], tasks[1:], tasks[:-1], 0, "Correlation",
    lambda v: f"{round(v, 2) + 0:.2f}".replace("0.", "."), n_tasks, 1, cax,
)
ax.set_yticks([n_tasks - 1.5], minor=True)
fig.suptitle("Task correlation of input gradients")  # centred on the figure, not on the grid beside the long task names
fig.tight_layout()
fig.savefig(args.output_dir / "task_correlation.png")
