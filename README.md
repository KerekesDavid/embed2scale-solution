# Fused Geospatial Embeddings for Compressed Neural Representations

Code for the paper *Fused Geospatial Embeddings for Compressed Neural Representations: A Winning
Solution to the Embed2Scale Challenge*. Our solution achieved the highest Q-mean on the
[evaluation leaderboard](https://eval.ai/web/challenges/challenge-page/2465/leaderboard/6117) of the
[Embed2Scale](https://eval.ai/web/challenges/challenge-page/2465/overview) challenge, and we first
presented it at the [REO workshop](https://sites.google.com/view/reoeurips) at EurIPS
([short paper](https://github.com/REO-workshop/2025-EurIPS-REO-workshop/blob/main/papers/Fused_Kerekes.pdf)).

The method embeds each SSL4EO-S12 data cube with five frozen geospatial foundation models (FMs):
Copernicus-FM, CROMA, DOFA, Prithvi-EO-2.0 and Scale-MAE. A two-layer autoencoder then compresses
the concatenated embeddings into one 1024-dimensional vector. 

This repository reproduces the paper's results, which use the corrected Prithvi-EO-2.0 and Scale-MAE 
embeddings and the inverse-variance loss weights. The code of the original challenge submission is available
in the challenge branch.

## Setup

Clone the repository, Copernicus-FM (needed for its embeddings) and install the environment:

```
git clone git@github.com:KerekesDavid/embed2scale-solution.git
cd embed2scale-solution
git clone https://github.com/zhu-xlab/Copernicus-FM.git foundation_embeddings/Copernicus-FM
mamba env create --file environment.yaml
mamba activate embed2scale-solution
```

Download the FM checkpoints (DOFA is loaded through `torch.hub`):

```
cd foundation_embeddings/pretrained_models
wget https://huggingface.co/wangyi111/Copernicus-FM/resolve/main/CopernicusFM_ViT_base_varlang_e100.pth
wget https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M/resolve/main/Prithvi_EO_V2_600M.pt
wget https://github.com/bair-climate-initiative/scale-mae/releases/download/base-800/scalemae-vitlarge-800.pth
wget https://huggingface.co/antofuller/CROMA/resolve/main/CROMA_large.pt
cd ../..
```

Download [SSL4EO-S12-downstream](https://huggingface.co/datasets/embed2scale/SSL4EO-S12-downstream)
and recreate the `dev` and `eval` phases of the challenge as described in its README, so that
`data/SSL4EO-S12-downstream/` contains `data_dev/`, `data_eval/` and `labels/`.

Install [NeuCo-Bench](https://github.com/embed2scale/NeuCo-Bench) next to this repository in its
own environment, at the commit we used, with our patch applied.

The patch saves the linear probe of every fold, which the attribution analysis needs, and 
removes NeuCo-Bench's fixed seed, as for our results: a fixed seed would tie every score 
to one initialization of the probes. Scoring the same embeddings twice therefore gives 
slightly different results. Then add the two noise tasks to the labels:

```
git clone https://github.com/embed2scale/NeuCo-Bench.git ../NeuCo-Bench
git -C ../NeuCo-Bench checkout b6c093b
git -C ../NeuCo-Bench apply ../embed2scale-solution/neuco/neuco-bench.patch
# install ../NeuCo-Bench/requirements.txt into a separate environment, then:
export NEUCO_DIR=../NeuCo-Bench NEUCO_PYTHON=<python of the NeuCo-Bench environment>

ln -s SSL4EO-S12-downstream/labels data/labels
python neuco/make_noise_labels.py data/labels data/labels_with_noise
```

## Reproducing the paper

All commands run from the repository root. Training runs go to `experiments/`, everything else
to `results/`: the NeuCo-Bench scores and intermediate outputs to its subfolders, the tables and
figures of the paper to `results/` itself, where the committed files are our outputs for comparison.

**FM embeddings**:

```
cd foundation_embeddings && bash generate_embeddings.sh && cd ..
```

**Inverse-variance loss weights**, hard-coded in `train.py`:

```
python analysis/loss_weights.py
```

**Ablation** (Table II, the ablation heatmap, and the attribution and task correlation figures):
the 14 rows of `scripts/ablation_rows.txt`, 16 runs with random seeds each, scored on the labels with noise tasks.

```
bash scripts/ablation.sh
python analysis/ablation.py      # ablation_table.csv, ablation_heatmap_q.csv, ablation_grid_plot.png
python analysis/attribution.py   # attribution*.csv, attribution.png, task_correlation.png
```

**Training dynamics** (the figures of the training dynamics section): one 1200-epoch run with a
constant learning rate, with checkpoints scored every 10 and 50 epochs, then re-probed with
replicas of the NeuCo-Bench probe.

```
bash scripts/training_dynamics.sh
python analysis/training_dynamics.py   # training_dynamics*.png, probe_dynamics.png, probe_sample_size.png, embedding_variance.png
```

A single training run, which also exports the NeuCo-Bench submission file `checkpoint_best.csv`:

```
python train.py experiments/my_run   # all five FMs, the paper's settings
```

## Layout

```
train.py, model.py, embeddings.py   training, the autoencoder, loading the FM embeddings
foundation_embeddings/              embedding the data cubes with the five FMs
neuco/                              the NeuCo-Bench patch and the noise tasks
scripts/                            running the experiments of the paper 
analysis/                           tables, figures and numbers of the paper
results/                            outputs of analysis: tables and figures
```
