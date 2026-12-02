"""Prithvi-EO-2.0-600M embeddings: mean and standard deviation over the output tokens of the last
layer, with the four seasons of S2L1C as the four input frames.

Usage (from this directory): python embed_prithvi.py DATA_SPLIT_DIR OUTPUT.npz [--limit N]
Output: {id: float32 (1, 2560)} under "embeddings", and the ids that failed under "failed_files".
"""

import argparse
import os

import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from challenge_dataset import E2SChallengeDataset
from prithvi_mae import PrithviMAE

# Prithvi's input bands (HLS B02-B07, i.e. S2 B2, B3, B4, B8A, B11, B12) as indices into the 13
# S2L1C bands, and its normalisation statistics
BANDS = [1, 2, 3, 8, 11, 12]
MEAN = torch.tensor([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0])[None, :, None, None]
STD = torch.tensor([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0])[None, :, None, None]

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("output")
parser.add_argument("--limit", type=int, default=None, help="only embed the first N cubes")
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configuration from config.json of ibm-nasa-geospatial/Prithvi-EO-2.0-600M on Hugging Face
model = PrithviMAE(
    img_size=224, patch_size=(1, 14, 14), num_frames=4, in_chans=6, embed_dim=1280, depth=32,
    num_heads=16, decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0,
    coords_encoding=[], coords_scale_learn=False, mask_ratio=0.75, norm_pix_loss=False,
)
checkpoint = torch.load("./pretrained_models/Prithvi_EO_V2_600M.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint, strict=True)
model.eval().to(device)

dataset = E2SChallengeDataset(
    args.data_dir,
    modalities=["s2l1c"],
    dataset_name="bands",
    transform=None,
    concat=False,
    output_file_name=True,
    shift_s2_channels=False,
)

embeddings, failed = {}, []
for idx in tqdm(range(len(dataset) if args.limit is None else args.limit)):
    sample = dataset[idx]
    try:
        # (1, season, band, H, W) -> normalised (season, 6, 224, 224) -> (1, 6, season, 224, 224)
        x = sample["data"]["s2l1c"][0, :, BANDS].to(device)
        x = transforms.functional.resize((x - MEAN.to(device)) / STD.to(device), [224, 224], antialias=True)
        x = x.permute(1, 0, 2, 3)[None]
        with torch.no_grad():
            tokens = model.forward_features(x, None, None)[-1][0]  # (tokens, 1280)
        embeddings[sample["file_name"]] = torch.cat([tokens.mean(0), tokens.std(0)])[None].float().cpu().numpy()
    except Exception as e:
        print(f"Failed on {sample['file_name']}: {e}")
        failed.append(sample["file_name"])

print(f"{len(embeddings)} embeddings, {len(failed)} failed")
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
np.savez_compressed(args.output, embeddings=embeddings, failed_files=np.array(failed, dtype=object))
