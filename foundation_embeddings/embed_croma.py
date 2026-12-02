"""CROMA (large) embeddings: per season, the joint S1 + S2L2A GAP output.

Usage (from this directory): python embed_croma.py DATA_SPLIT_DIR OUTPUT_DIR [--limit N]
Writes one file OUTPUT_DIR/<id>_embedding.npz per cube, holding float16 (1024, 4).
"""

import argparse
import os
import pathlib

import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from challenge_dataset import S1GRD_MEAN, S1GRD_STD, S2L2A_MEAN, S2L2A_STD, E2SChallengeDataset, collate_fn
from use_croma import PretrainedCROMA

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("output_dir", type=pathlib.Path)
parser.add_argument("--limit", type=int, default=None, help="only embed the first N cubes")
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PretrainedCROMA(
    pretrained_path="./pretrained_models/CROMA_large.pt", size="large", modality="both", image_resolution=264
).to(device)

dataset = E2SChallengeDataset(
    args.data_dir,
    modalities=["s2l2a", "s1"],
    dataset_name="bands",
    transform=transforms.Normalize(mean=S2L2A_MEAN + S1GRD_MEAN, std=S2L2A_STD + S1GRD_STD),
    concat=False,
    output_file_name=True,
    shift_s2_channels=False,
)
if args.limit is not None:
    dataset = torch.utils.data.Subset(dataset, range(args.limit))
# 16 workers need about 80 GB of RAM, 4 fit in 37 GB; the output does not depend on it
loader = torch.utils.data.DataLoader(
    dataset, batch_size=8, num_workers=int(os.environ.get("CROMA_WORKERS", 4)), collate_fn=collate_fn
)

args.output_dir.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    for batch in tqdm(loader):
        s1, s2 = batch["data"]["s1"], batch["data"]["s2l2a"]  # (batch, season, channel, H, W)
        seasons = [
            model(SAR_images=s1[:, t].to(device), optical_images=s2[:, t].to(device))["joint_GAP"]
            for t in range(s1.shape[1])
        ]
        outputs = torch.stack(seasons, dim=2)  # (batch, 1024, season)
        for output, file_name in zip(outputs, batch["file_name"]):
            np.savez_compressed(args.output_dir / f"{file_name}_embedding.npz", output.numpy(force=True).astype(np.float16))
