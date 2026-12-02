"""DOFA embeddings: per season, one 768-dim vector for S1 and one for S2L1C, concatenated.

Usage (from this directory): python embed_dofa.py DATA_SPLIT_DIR OUTPUT.npz [--limit N]
Output: {id: float32 (4, 1536)} under "embeddings", and the ids that failed under "failed_files".
"""

import argparse
import os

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

# Central wavelengths in µm
WAVELENGTHS = {
    "s1": [5.405, 5.405],
    "s2l1c": [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.842, 0.865, 0.945, 1.375, 1.610, 2.190],
}

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("output")
parser.add_argument("--limit", type=int, default=None, help="only embed the first N cubes")
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = torch.hub.load("zhu-xlab/DOFA", "vit_base_dofa", pretrained=True)
model.eval().to(device)

dataset = E2SChallengeDataset(
    args.data_dir,
    modalities=["s1", "s2l1c"],
    dataset_name="bands",
    transform=transforms.Normalize(
        mean=S1GRD_MEAN_SSL4EO + S2L1C_MEAN_SSL4EO, std=S1GRD_STD_SSL4EO + S2L1C_STD_SSL4EO
    ),
    concat=False,
    output_file_name=True,
    shift_s2_channels=True,
)
resize = transforms.Resize((224, 224), antialias=True)

embeddings, failed = {}, []
for idx in tqdm(range(len(dataset) if args.limit is None else args.limit)):
    sample = dataset[idx]
    try:
        with torch.no_grad():
            seasons = []
            for t in range(4):
                features = [
                    model.forward_features(resize(sample["data"][m][:, t].to(device)), wave_list=WAVELENGTHS[m])
                    .cpu().numpy().flatten()
                    for m in ["s1", "s2l1c"]
                ]
                seasons.append(np.concatenate(features))
        embeddings[sample["file_name"]] = np.stack(seasons)
    except Exception as e:
        print(f"Failed on {sample['file_name']}: {e}")
        failed.append(sample["file_name"])

print(f"{len(embeddings)} embeddings, {len(failed)} failed")
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
np.savez_compressed(args.output, embeddings=embeddings, failed_files=np.array(failed, dtype=object))
