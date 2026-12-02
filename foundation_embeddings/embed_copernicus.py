"""Copernicus-FM embeddings: one 768-dim vector per season from the 15 S1 + S2L1C channels.

Usage (from this directory): python embed_copernicus.py DATA_SPLIT_DIR OUTPUT.npz [--limit N]
Output: {id: float32 (4, 768)} under "embeddings", and the ids that failed under "failed_files".
"""

import argparse
import os
import sys

import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from challenge_dataset import (
    S1GRD_MEAN_SSL4EO,
    S1GRD_STD_SSL4EO,
    S2L1C_MEAN_SSL4EO,
    S2L1C_STD_SSL4EO,
    E2SChallengeDataset,
)

sys.path.append("./Copernicus-FM/Copernicus-FM")
from src.model_vit import vit_base_patch16  # noqa: E402

# Central wavelengths and bandwidths in nm: S1 VV, VH, then the 13 S2L1C bands
WAVELENGTHS = [5e7, 5e7, 443, 492, 560, 665, 704, 740, 783, 833, 865, 945, 1374, 1614, 2190]
BANDWIDTHS = [100, 100, 21, 66, 36, 31, 15, 15, 20, 106, 21, 20, 31, 91, 175]

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("output")
parser.add_argument("--limit", type=int, default=None, help="only embed the first N cubes")
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = vit_base_patch16(num_classes=10, global_pool=False)
checkpoint = torch.load("./pretrained_models/CopernicusFM_ViT_base_varlang_e100.pth", map_location="cpu")
print(model.load_state_dict(checkpoint.get("model", checkpoint), strict=False))
model.eval().to(device)

dataset = E2SChallengeDataset(
    args.data_dir,
    modalities=["s1", "s2l1c"],
    dataset_name="bands",
    transform=transforms.Normalize(
        mean=S1GRD_MEAN_SSL4EO + S2L1C_MEAN_SSL4EO, std=S1GRD_STD_SSL4EO + S2L1C_STD_SSL4EO
    ),
    concat=True,
    output_file_name=True,
    shift_s2_channels=True,
)
resize = transforms.Resize((224, 224), antialias=True)
no_metadata = torch.full((1, 4), float("nan"), device=device)

embeddings, failed = {}, []
for idx in tqdm(range(len(dataset) if args.limit is None else args.limit)):
    sample = dataset[idx]
    cube = sample["data"]  # (1, season, channel, H, W)
    try:
        with torch.no_grad():
            seasons = []
            for t in range(4):
                image = resize(cube[:, t].to(device))
                _, embedding = model(image, no_metadata, WAVELENGTHS, BANDWIDTHS, None, "spectral", 16)
                seasons.append(embedding.cpu().numpy().flatten())
        embeddings[sample["file_name"]] = np.stack(seasons)
    except Exception as e:
        print(f"Failed on {sample['file_name']}: {e}")
        failed.append(sample["file_name"])

print(f"{len(embeddings)} embeddings, {len(failed)} failed")
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
np.savez_compressed(args.output, embeddings=embeddings, failed_files=np.array(failed, dtype=object))
