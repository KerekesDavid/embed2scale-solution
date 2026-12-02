"""Scale-MAE (ViT-Large) embeddings: per season, the mean output token of an S1 and of an S2L1C
false-colour image, concatenated.

Usage (from this directory): python embed_scale_mae.py DATA_SPLIT_DIR OUTPUT.npz [--limit N]
Output: {id: float32 (4, 2048)} under "embeddings", and the ids that failed under "failed_files".
"""

import argparse
import os

import numpy as np
import torch
from torchgeo.models.scale_mae import scalemae_large_patch16
from torchvision import transforms
from tqdm import tqdm

from challenge_dataset import (
    S1GRD_MEAN_SSL4EO,
    S1GRD_STD_SSL4EO,
    S2L1C_MEAN_SSL4EO,
    S2L1C_STD_SSL4EO,
    E2SChallengeDataset,
)

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("output")
parser.add_argument("--limit", type=int, default=None, help="only embed the first N cubes")
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The checkpoint holds the encoder weights under "model". Only the classification head, unused
# here, is missing from it; its decoder weights are not needed.
model = scalemae_large_patch16()
checkpoint = torch.load("./pretrained_models/scalemae-vitlarge-800.pth", map_location="cpu", weights_only=False)
checkpoint = {k: v for k, v in checkpoint["model"].items() if k in model.state_dict()}
message = model.load_state_dict(checkpoint, strict=False)
assert set(message.missing_keys) <= {"head.weight", "head.bias"} and not message.unexpected_keys, message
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
    s1, s2 = sample["data"]["s1"].to(device), sample["data"]["s2l1c"].to(device)
    try:
        with torch.no_grad():
            seasons = []
            for t in range(4):
                # Three-channel images: VV, VH, VV for S1 and channels 7, 3, 2 for S2L1C
                s1_image = torch.cat([s1[:, t], s1[:, t, 0:1]], dim=1)
                s2_image = torch.cat([s2[:, t, 7:8], s2[:, t, 3:4], s2[:, t, 2:3]], dim=1)
                features = [
                    model.forward_features(resize(image)).mean(dim=1).cpu().numpy().flatten()
                    for image in [s1_image, s2_image]
                ]
                seasons.append(np.concatenate(features))
        embeddings[sample["file_name"]] = np.stack(seasons)
    except Exception as e:
        print(f"Failed on {sample['file_name']}: {e}")
        failed.append(sample["file_name"])

print(f"{len(embeddings)} embeddings, {len(failed)} failed")
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
np.savez_compressed(args.output, embeddings=embeddings, failed_files=np.array(failed, dtype=object))
