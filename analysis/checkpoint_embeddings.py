"""Export the eval embeddings of the checkpoints of a long training run, for NeuCo-Bench.

Usage: python analysis/checkpoint_embeddings.py RUN_DIR [EPOCH ...]
Writes RUN_DIR/checkpoint_embeddings/checkpoint_<epoch>.csv for epochs 0, 10, ..., 200 and
250, 300, ..., 1200 (or only the given epochs), encoded like the eval embeddings in train.py.
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from embeddings import load_embeddings  # noqa: E402
from model import Encoder  # noqa: E402

EPOCHS = list(range(0, 201, 10)) + list(range(250, 1201, 50))

run = pathlib.Path(sys.argv[1])
epochs = [int(e) for e in sys.argv[2:]] or EPOCHS
config = json.loads((run / "config.json").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ids, x = load_embeddings(config["embeddings_dir"], "eval", config["sources"])
x = {k: v.to(device) for k, v in x.items()}
encoder = Encoder(sum(v[0].numel() for v in x.values())).to(device).eval()

(run / "checkpoint_embeddings").mkdir(exist_ok=True)
for epoch in tqdm(epochs):
    state = torch.load(run / f"checkpoint_{epoch}.pth", map_location=device, weights_only=True)
    encoder.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.net.")})
    with torch.no_grad():
        embeddings = [
            encoder({k: v[i : i + 8] for k, v in x.items()}).cpu().numpy().astype(np.float16)
            for i in range(0, len(ids), 8)
        ]
    submission = pd.DataFrame(np.concatenate(embeddings))
    submission.insert(0, "id", ids)
    submission.to_csv(run / "checkpoint_embeddings" / f"checkpoint_{epoch}.csv", index=False)
