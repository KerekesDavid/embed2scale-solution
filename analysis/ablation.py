"""Table II and the ablation heatmap: mean Q, mean R^2, Z_m and validation MSE of every row of
the ablation, with 95% confidence intervals over the seeds.

Usage: python analysis/ablation.py [--experiments experiments/ablation]
           [--results results/ablation] [--output_dir results]

Each run in --experiments (written by train.py) is matched to its NeuCo-Bench result in
--results by name. Q and R^2 are averaged over the nine tasks, without the random and noise tasks.
Z_m standardises the per-task Q of each row with the mean and SD over the rows of the table.
MSE is the lowest validation loss of the run divided by its number of FMs, so that rows that fuse
different numbers of FMs are comparable (the loss sums one weighted MSE per FM).
Writes ablation_table.csv, ablation_heatmap_q.csv and ablation_grid_plot.png.
"""

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASKS = [
    "biomass_mean", "biomass_std", "clouds_reg", "crops", "heatisland_mean", "heatisland_std",
    "landcover_agriculture", "landcover_forest", "nodata",
]
# (label, FMs, dropout) of each row, in groups separated by white lines in the heatmap
GROUPS = [
    [
        ("Prithvi-EO-2.0 (Pr)", ["prithvi"], 0.1),
        ("Scale-MAE (Sc)", ["scalemae"], 0.1),
        ("Copernicus-FM (Co)", ["copernicus"], 0.1),
        ("CROMA (CR)", ["croma"], 0.1),
        ("DOFA (D)", ["dofa"], 0.1),
    ],
    [
        ("Pr + Sc", ["prithvi", "scalemae"], 0.1),
        ("Pr + Sc + Co", ["prithvi", "scalemae", "copernicus"], 0.1),
        ("Pr + Sc + Co + CR", ["prithvi", "scalemae", "copernicus", "croma"], 0.1),
        ("Pr + Sc + Co + D", ["prithvi", "scalemae", "copernicus", "dofa"], 0.1),
    ],
    [
        ("D + CR", ["dofa", "croma"], 0.1),
        ("D + CR + Co", ["dofa", "croma", "copernicus"], 0.1),
        ("D + CR + Co + Sc", ["dofa", "croma", "copernicus", "scalemae"], 0.1),
    ],
    [
        ("All", ["copernicus", "dofa", "croma", "prithvi", "scalemae"], 0.1),
        ("All, no dropout", ["copernicus", "dofa", "croma", "prithvi", "scalemae"], 0.0),
    ],
]
ROWS = [row for group in GROUPS for row in group]

parser = argparse.ArgumentParser()
parser.add_argument("--experiments", type=pathlib.Path, default="experiments/ablation")
parser.add_argument("--results", type=pathlib.Path, default="results/ablation")
parser.add_argument("--output_dir", type=pathlib.Path, default="results")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

# Read every run: its row, lowest validation MSE per FM, and per-task Q and R^2 (F1 for classification)
benchmark_runs = sorted(d for d in args.results.iterdir() if (d / "results_summary.json").exists())
runs = []
for experiment in sorted(args.experiments.iterdir()):
    config = json.loads((experiment / "config.json").read_text())
    row = [label for label, fms, dropout in ROWS if set(fms) == set(config["sources"]) and dropout == config["dropout"]]
    # NeuCo-Bench names its runs <method name>_<YYYYmmdd_HHMMSS>; take the latest
    benchmark = [d for d in benchmark_runs if re.fullmatch(rf"{re.escape(experiment.name)}_\d{{8}}_\d{{6}}", d.name)]
    if not row or not benchmark:
        print(f"Skipping {experiment.name}: " + ("not a row of the table" if not row else "not scored"))
        continue
    run = {"row": row[0], "MSE": pd.read_csv(experiment / "train_log.csv").val_mse.min() / len(config["sources"])}
    for task in TASKS + ["noise_reg", "noise_cls"]:
        result = json.loads((benchmark[-1] / task / f"{task}_result.json").read_text())
        run[("q", task)], run[("r", task)] = result["q_stat"], result["mean_score"]
    runs.append(run)
runs = pd.DataFrame(runs)
q = runs[[("q", t) for t in TASKS]].set_axis(TASKS, axis=1)
r2 = runs[[("r", t) for t in TASKS]].set_axis(TASKS, axis=1)

# Z: per-task Q standardised over the rows of the table (population SD), averaged over the tasks
heatmap = q.groupby(runs.row).mean().loc[[label for label, _, _ in ROWS]]
z = ((q - heatmap.mean()) / heatmap.std(ddof=0)).mean(axis=1)
runs["Q"], runs["R2"], runs["Z_m"] = q.mean(axis=1), r2.mean(axis=1), z

table = []
for label, _, _ in ROWS:
    row = runs[runs.row == label]
    out = {"row": label, "n": len(row)}
    for metric in ["Q", "R2", "Z_m", "MSE"]:
        out[metric] = row[metric].mean()
        out[f"{metric}_CI95"] = 1.96 * row[metric].std(ddof=1) / np.sqrt(len(row))
    out["noise_reg_R2_mean"] = row[("r", "noise_reg")].mean()
    out["noise_reg_R2_max"] = row[("r", "noise_reg")].max()
    out["noise_cls_F1_mean"] = row[("r", "noise_cls")].mean()
    table.append(out)
table = pd.DataFrame(table)
table.round(6).to_csv(args.output_dir / "ablation_table.csv", index=False)
heatmap.round(4).to_csv(args.output_dir / "ablation_heatmap_q.csv")
pd.set_option("display.width", 250)
print(table.round(3).to_string(index=False))

# Heatmap of the per-task Q, coloured by the per-task standardised Q
plt.rcParams.update({"font.size": 7})
values = heatmap.values
colors = (values - values.mean(axis=0, keepdims=True)) / values.std(axis=0, keepdims=True)
fig, ax = plt.subplots(figsize=(3.9, 3.25 + 0.25 * (len(ROWS) - 10)))
image = ax.imshow(colors, vmin=-2.5, vmax=2.5, cmap="coolwarm")
colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
colorbar.ax.set_ylabel("Task Normalized Score", rotation=-90, va="bottom")
ax.set_xticks(range(len(TASKS)), labels=TASKS, rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(ROWS)), labels=[label.split(" (")[0] for label, _, _ in ROWS])
for i in range(values.shape[0]):
    for j in range(values.shape[1]):
        color = "w" if abs(colors[i, j]) > 1.33 else "black"
        ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", color=color, size=5.5)
ax.set_title("Scores by foundation network and task")
ax.spines[:].set_visible(False)
ax.set_yticks(list(np.cumsum([len(g) for g in GROUPS[:-1]]) - 0.525), minor=True)
ax.grid(which="minor", color="w", linestyle="-", linewidth=1.8)
ax.tick_params(which="minor", bottom=False, left=False)
fig.tight_layout()
fig.savefig(args.output_dir / "ablation_grid_plot.png", dpi=400)
