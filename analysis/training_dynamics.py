"""The figures of the training dynamics section, for the fusion run with a constant learning rate, up to epoch 1200.

Usage: python analysis/training_dynamics.py [--run experiments/training_dynamics]
           [--results results/training_dynamics] [--analysis results/probe_analysis]
           [--output_dir results]

Reads the NeuCo-Bench scores of the checkpoints and the outputs of probe_variants.py,
probe_dynamics.py and pc_learning.py (all from scripts/training_dynamics.sh).
Writes training_dynamics.png (validation MSE, per-task and mean Q), training_dynamics_pcs.png (input principal components reconstructed), probe_dynamics.png (inside
the NeuCo-Bench probe), probe_sample_size.png (decline of R^2 vs n_train - d) and embedding_variance.png (shared offset
and variance across samples of the standardized checkpoint embeddings), and prints the
numbers quoted in the text.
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

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=pathlib.Path, default="experiments/training_dynamics")
parser.add_argument("--results", type=pathlib.Path, default="results/training_dynamics")
parser.add_argument("--analysis", type=pathlib.Path, default="results/probe_analysis")
parser.add_argument("--output_dir", type=pathlib.Path, default="results")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
MAX_EPOCH = 1200
MAX_PROBE_EPOCH = 40
DIM = 1024
# The style of the other figures of the paper (ablation.py, attribution.py)
plt.rcParams.update({"font.size": 7, "savefig.dpi": 400, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

# ---- Data: per-task NeuCo-Bench scores (Q and mean R^2) of every scored checkpoint
rows = []
for path in args.results.glob("checkpoint_*/*/*_result.json"):
    if path.parent.name.startswith(("random", "noise")):
        continue
    epoch = int(re.fullmatch(r"checkpoint_(\d+)_\d{8}_\d{6}", path.parents[1].name).group(1))
    result = json.loads(path.read_text())
    rows.append(dict(epoch=epoch, task=path.parent.name, q=result["q_stat"], r2=result["mean_score"]))
neuco = pd.DataFrame(rows)
scores = neuco[neuco.epoch <= MAX_EPOCH]
q_task = scores.pivot(index="epoch", columns="task", values="q")
r2_task = scores.pivot(index="epoch", columns="task", values="r2")
q_mean = q_task.mean(axis=1)
mse = pd.read_csv(args.run / "train_log.csv").set_index("epoch").val_mse.dropna()
q_peak, mse_min = q_mean.idxmax(), mse.idxmin()

# Task sizes: labeled samples, training samples per fold (10% held out), and the margin over d
variants = pd.concat([pd.read_csv(p) for p in args.analysis.glob("probe_variants_epoch_*.csv")])
n = variants.groupby("task").n.first()
excess = n - np.ceil(0.1 * n).astype(int) - DIM
tasks = n.sort_values().index.tolist()
small, large = [t for t in tasks if excess[t] < 500], [t for t in tasks if excess[t] >= 500]
# Task colors from the coolwarm palette of the heatmaps: red for the tasks with few samples, blue for the others
color = {"clouds_reg": 1.0, "biomass_mean": 0.89, "biomass_std": 0.89, "heatisland_mean": 0.79, "heatisland_std": 0.79,
         "crops": 0.70, "landcover_agriculture": 0.18, "landcover_forest": 0.18, "nodata": 0.0}
color = {t: plt.cm.coolwarm(v) for t, v in color.items()}
style = {"biomass_std": "--", "heatisland_std": "--", "landcover_forest": "--", "crops": "-."}


def window(ax, labels=False):
    """Shade the epochs between the highest mean Q and the lowest validation MSE."""
    ax.axvspan(q_peak, mse_min, color="0.92", zorder=0, lw=0)
    if labels:
        for x, s in [(q_peak, r"peak $\overline{Q}$"), (mse_min, "min. val. MSE")]:
            ax.text(x, 1.01, s, transform=ax.get_xaxis_transform(), fontsize=5, color="0.4", ha="center", va="bottom")


# ---- Figure: validation MSE with the mean Q on a twin axis (top), per-task Q with the mean Q (bottom)
fig, (ax_mse, ax) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True, height_ratios=[1, 2.2], layout="constrained")
m = mse[(mse.index >= 5) & (mse.index <= MAX_EPOCH)]  # epoch 0 (MSE 5.4) is off the scale
ax_mse.plot(m.index, m.values, "C0", lw=1)
ax_mse.set_yscale("log")
ax_mse.set_ylim(0.065, 0.2)
ax_mse.set_yticks([0.07, 0.1, 0.15, 0.2])
ax_mse.set_yticklabels(["0.07", "0.1", "0.15", "0.2"])
ax_mse.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_mse.set_ylabel("Validation MSE", color="C0")
twin = ax_mse.twinx()
twin.plot(q_mean.index, q_mean.values, "C1", lw=1)
twin.set_ylabel(r"$\overline{Q}$", color="C1")
twin.spines["right"].set_visible(True)
window(ax_mse, labels=True)
for t in small + large:
    ax.plot(q_task.index, q_task[t], color=color[t], ls=style.get(t, "-"), lw=1, label=f"{t} ({n[t]})")
ax.plot(q_mean.index, q_mean.values, color="C1", lw=1.6, label=r"$\overline{Q}$")  # as on the twin axis above
window(ax)
ax.axhline(0, color="0.6", lw=0.5)
ax.set_xlim(0, MAX_EPOCH)
ax.set_xlabel("Epoch")
ax.set_ylabel("$Q_t$")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=5.5, handlelength=2.2, columnspacing=1.0,
           title="Task (labeled samples)", title_fontsize=5.5)
fig.savefig(args.output_dir / "training_dynamics.png", bbox_inches="tight", pad_inches=0.02)  # keeps the twin axis label
plt.close(fig)

# ---- Figure: fraction of the variance along the input principal components that is reconstructed
pc = pd.read_csv(args.analysis / "pc_learning.csv")
pc = pc[(pc.epoch <= MAX_EPOCH) & (pc.epoch > 0)]
# The components beyond the 1024-dimensional bottleneck are never learned: one bin for all of them
pc["bin"] = pc.bin.where(pc.bin.str.split("-").str[0].astype(int) < 1024, "1024-5148")
pc = pc.groupby(["epoch", "split", "bin"], sort=False)[["err", "var"]].sum().reset_index()
pc["explained"] = 1 - pc.err / pc["var"]
bins = list(dict.fromkeys(pc.bin))
# The coolwarm palette of the other figures, red for the high-variance components, without its pale middle
shades = 1 - np.r_[np.linspace(0, 0.36, len(bins) // 2), np.linspace(0.64, 1, len(bins) - len(bins) // 2)]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.5), sharey=True, layout="constrained")
for ax, split, title in zip(axes, ["dev", "eval"], ["Training set", "Validation set"]):
    for b, shade in zip(bins, shades):
        s = pc[(pc.split == split) & (pc.bin == b)].sort_values("epoch")
        first, last = b.split("-")
        ax.plot(s.epoch, s.explained.clip(lower=0), color=plt.cm.coolwarm(shade), lw=1, label=first if first == last else b)
    window(ax)
    ax.set_xscale("log")
    ax.set_xlim(5, MAX_EPOCH)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Epoch")
    ax.set_title(title)
axes[0].set_ylabel("Reconstructed fraction of variance")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=5, handlelength=1.4,
           columnspacing=0.8, title="Input principal components (decreasing variance)", title_fontsize=5.5)
fig.savefig(args.output_dir / "training_dynamics_pcs.png")
plt.close(fig)

# ---- Figure: inside the probe, train and test R^2 per probe epoch from a random and a zero start
dynamics = pd.concat([pd.read_csv(p) for p in args.analysis.glob("probe_dynamics_*.csv")])
dynamics = dynamics.drop(columns="fold").groupby(["task", "checkpoint", "epoch"]).mean()
dynamics_tasks = ["clouds_reg", "biomass_mean", "landcover_forest"]
checkpoints = sorted(dynamics.index.get_level_values("checkpoint").unique())
c_random, c_zero = "C1", "C0"
fig, axes = plt.subplots(len(checkpoints), len(dynamics_tasks), figsize=(3.5, 3.0), sharex=True, sharey=True, layout="constrained")
for row, checkpoint in enumerate(checkpoints):
    for col, task in enumerate(dynamics_tasks):
        ax = axes[row, col]
        g = dynamics.loc[(task, checkpoint)]
        g = g[(g.index >= 1) & (g.index <= MAX_PROBE_EPOCH)]
        for start, c in [("zero", c_zero), ("random", c_random)]:
            ax.plot(g.index, g[f"train_r2_{start}"], color=c, lw=0.7, ls=":")
            ax.plot(g.index, g[f"test_r2_{start}"], color=c, lw=1)
        ax.fill_between(g.index, g.test_r2_zero, g.train_r2_zero, color=c_zero, alpha=0.12, lw=0)
        ax.fill_between(g.index, g.test_r2_random, g.train_r2_random, color=c_random, alpha=0.12, lw=0)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.axvspan(20, MAX_PROBE_EPOCH, color="0.93", zorder=0, lw=0)
        ax.set_xlim(0, MAX_PROBE_EPOCH)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_ylim(-0.6, 0.95)
        if row == 0:
            ax.set_title(f"{task}\n" + rf"$n_{{\mathrm{{train}}}} - d = {excess[task]}$" , fontsize=6)  # smaller than the default: three columns
        if row == len(checkpoints) - 1:
            ax.set_xlabel("Probe epoch")
    axes[row, 0].set_ylabel(f"$R^2$ @ epoch {checkpoint}")
axes[-1, 0].text(22, 0.03, "beyond\nNeuCo-\nBench", fontsize=4.5, color="0.4", va="bottom", transform=axes[-1, 0].get_xaxis_transform())
handles = [
    plt.Line2D([], [], color=c_zero, lw=0.7, ls=":"), plt.Line2D([], [], color=c_zero, lw=1),
    plt.Line2D([], [], color=c_random, lw=0.7, ls=":"), plt.Line2D([], [], color=c_random, lw=1),
    # matplotlib.patches.Patch(color=c_zero, alpha=0.12),
]
fig.legend(handles, ["zero start, train", "zero start, test", "random start, train", "random start, test"],
           fontsize=5.5, loc="outside lower center", ncol=3, handlelength=1.6, columnspacing=1.0)
fig.savefig(args.output_dir / "probe_dynamics.png")
plt.close(fig)

# ---- Figure: change of R^2 from encoder epoch 150 to 450 against the margin of the training samples over d,
# for the NeuCo-Bench probe and the same probe from zero weights (both from the same encoder checkpoints)
zero = variants[variants.variant == "zero"].pivot(index="epoch", columns="task", values="mean")
d_neuco, d_zero = r2_task.loc[450] - r2_task.loc[150], zero.loc[450] - zero.loc[150]
# Tasks labeled on the same samples share n_train - d: shift them slightly apart (in decades) so that each is
# visible; the heat island pair moves left of crops, which lies next to it
shift = {"biomass_mean": -0.06, "biomass_std": 0.06, "heatisland_mean": -0.15, "heatisland_std": -0.05, "crops": 0.05,
         "landcover_agriculture": -0.06, "landcover_forest": 0.06}
fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
for t in tasks:
    x = excess[t] * 10 ** shift.get(t, 0)
    ax.plot([x, x], [d_neuco[t], 0], color=color[t], lw=0.5, alpha=0.6, zorder=1)
    ax.scatter(x, d_neuco[t], s=14, color=color[t], marker="s", edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(x, d_zero[t], s=14, facecolor="none", edgecolor=color[t], marker="^", lw=0.8, zorder=3)
    ax.annotate(t, (x, min(d_neuco[t], d_zero[t])), xytext=(0, -5), textcoords="offset points", fontsize=4.5, color="0.25",
                rotation=90, ha="center", va="top", zorder=4)
ax.axhline(0, color="0.6", lw=0.5)
ax.set_xscale("log")
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1000"])
ax.set_xlim(1, 12000)
ax.set_ylim(-0.26, 0.03)
ax.set_xlabel(r"$n_{\mathrm{train}} - d$")
ax.set_ylabel(r"$\Delta R^2$")
markers = [plt.Line2D([], [], color="0.3", marker=m, ls="", ms=4, mfc=f) for m, f in [("s", "0.3"), ("^", "none")]]
fig.legend(markers, ["NeuCo-Bench probe", "probe trained from zero weights"], fontsize=5.5, loc="outside lower center", ncol=2)
fig.savefig(args.output_dir / "probe_sample_size.png")
plt.close(fig)

# ---- Figure: variance of the exported embeddings after NeuCo-Bench's standardization
# With one global mean and SD, the mean squared entry is 1, so averaged over the dimensions, the variance
# across samples and the squared mean (an offset shared by all samples) add up to 1. nodata labels every
# eval cube, so the whole export is what
# probe_variants.py and NeuCo-Bench standardize.
spread = []
for path in args.run.glob("checkpoint_embeddings/checkpoint_*.csv"):
    epoch = int(path.stem.split("_")[1])
    if epoch <= MAX_EPOCH:
        raw = pd.read_csv(path, index_col="id").values.astype(np.float64)
        standardized = (raw - raw.mean()) / raw.std()
        spread.append(dict(epoch=epoch, variance=standardized.var(0).mean(), offset=(standardized.mean(0) ** 2).mean()))
spread = pd.DataFrame(spread).set_index("epoch").sort_index()
gap = variants[variants.task != "noise_reg"].pivot_table(index="epoch", columns="variant", values="mean")
gap = (gap.default - gap.zero).rename("gap").to_frame().join(spread)  # negative: R^2 lost by the random start
c_var, c_offset = plt.cm.coolwarm(0.85), plt.cm.coolwarm(0.15)
fig, (ax, ax_gap) = plt.subplots(2, 1, figsize=(3.5, 3.4), height_ratios=[1.2, 1], layout="constrained")
ax.plot(spread.index, spread.variance, color=c_var, lw=1, label="variance across samples")
ax.plot(spread.index, spread.offset, color=c_offset, lw=1, label="squared mean (offset shared by all samples)")
# The epochs that bound the conversion in the text, each value on the side away from the other curve
for epoch in [150, 350]:
    var, offset = spread.loc[epoch, "variance"], spread.loc[epoch, "offset"]
    for value, other, c in [(var, offset, c_var), (offset, var, c_offset)]:
        above = value > other
        ax.scatter(epoch, value, s=10, color=c, edgecolor="white", lw=0.4, zorder=3)
        ax.annotate(f"{value:.2f}", (epoch, value), xytext=(0, 4 if above else -4), textcoords="offset points", fontsize=5, color=c,
                    ha="center", va="bottom" if above else "top")
window(ax, labels=True)
ax.set_xlim(0, MAX_EPOCH)
ax.set_ylim(0, 1)
ax.set_xlabel("Encoder epoch")
ax.set_ylabel("Mean over dimensions")
ax.legend(loc="lower right", fontsize=5.5)
fit = np.polyfit(gap.variance, gap.gap, 1)
x = np.linspace(gap.variance.min() - 0.02, gap.variance.max() + 0.02, 2)
ax_gap.plot(x, np.polyval(fit, x), color="0.6", lw=0.6, ls="--", zorder=1)
ax_gap.scatter(gap.variance, gap.gap, s=16, color="C1", edgecolor="white", lw=0.4, zorder=3)
for epoch, row in gap.iterrows():
    left = epoch in (400, 450)  # right of these dots are the 350 dot and the axis edge
    ax_gap.annotate(f"{epoch}", (row.variance, row.gap), xytext=(-4 if left else 4, 0), textcoords="offset points", fontsize=5, color="0.4",
                    va="center", ha="right" if left else "left")
ax_gap.text(0.03, 0.05, f"$r = {np.corrcoef(gap.variance, gap.gap)[0, 1]:.2f}$", transform=ax_gap.transAxes, fontsize=6, va="bottom")
ax_gap.set_xlabel("Variance across samples")
ax_gap.set_ylabel(r"$\Delta R^2$")
fig.savefig(args.output_dir / "embedding_variance.png")
plt.close(fig)

# ---- Numbers quoted in the text
print(f"Mean Q: {q_mean.loc[0]:.2f} at epoch 0, peak {q_mean.max():.2f} at {q_peak}, {q_mean.loc[450]:.2f} at 450, {q_mean.loc[MAX_EPOCH]:.2f} at {MAX_EPOCH}")
print(f"Validation MSE: lowest {mse.min():.4f} at epoch {mse_min}")
print("R^2 per task at encoder epoch 150 (NeuCo-Bench probe):", r2_task.loc[150].round(2).sort_values().to_dict())
print("Delta R^2 from encoder epoch 150 to 450:")
print(pd.DataFrame({"n": n, "n_train - d": excess, "NeuCo-Bench probe": d_neuco, "zero start": d_zero}).loc[tasks].round(3).to_string())
e = pc[pc.split == "eval"].pivot(index="epoch", columns="bin", values="explained")
print("Reconstructed fraction on the validation set, epochs 160 and 450:\n", e.loc[[160, 450], ["128-255", "256-511", "512-1023"]].round(2).to_string())
real = variants[variants.task != "noise_reg"]
v = real.groupby(["epoch", "variant"]).q.mean().unstack("variant")
print("Mean Q of the probe variants:\n", v.round(2).to_string())
s = variants.groupby("epoch")[["total_var", "mean_offset_norm"]].first()
print("Variance across samples and mean offset of the standardized embeddings:\n", s.round(1).to_string())
gap = real.pivot_table(index="epoch", columns="variant", values="mean")
gap = (gap.zero - gap.default).rename("gap").to_frame().join(s)
print(f"Correlation of the loss from the random start with the variance across samples: r = {np.corrcoef(gap.gap, gap.total_var)[0, 1]:.2f} "
      f"({len(gap)} checkpoints)")
for task in dynamics_tasks:
    for checkpoint in checkpoints:
        g = dynamics.loc[(task, checkpoint)]
        best = g.loc[1:20, "test_r2_zero"].idxmax()
        print(f"{task}, encoder epoch {checkpoint}: zero start peaks at probe epoch {best} ({g.test_r2_zero[best]:.2f}, train {g.train_r2_zero[best]:.2f}); "
              f"best random start in 20 epochs {g.loc[1:20, 'test_r2_random'].max():.2f}; random-start effect at probe epoch 5: {g.start_effect_test[5]:.2f}")
