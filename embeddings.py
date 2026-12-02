"""Loading the foundation model (FM) embeddings written by foundation_embeddings/."""

import pathlib

import numpy as np
import torch

FMS = ["copernicus", "dofa", "croma", "prithvi", "scalemae"]
# (channel, season) shape of each FM's embedding of one cube
SIZES = {
    "copernicus": (768, 4),
    "dofa": (1536, 4),
    "croma": (1024, 4),
    "prithvi": (2560, 1),
    "scalemae": (2048, 4),
}
FILES = {
    "copernicus": "copernicus-fm/copernicusfm_concat_temporal_raw_4x768_{split}.npz",
    "dofa": "dofa/dofa_temporal_raw_4x1536_{split}.npz",
    "croma": "croma-{split}-embeddings/embeddings",
    "prithvi": "prithvi2/prithvi2_600M_1x2560_{split}.npz",
    "scalemae": "scalemae/scalemae_vitlarge_temporal_data_{split}_4x2048.npz",
}


def load_embeddings(embeddings_dir, split, fms):
    """Returns the sorted cube ids and {fm: float32 tensor (cube, channel, season)}.

    The dict is in the encoder's input order, which is the reverse of FMS: the encoder
    concatenates its inputs in this order, and the trained checkpoints depend on it.
    """
    embeddings_dir = pathlib.Path(embeddings_dir)
    ids, out = None, {}
    for fm in reversed([fm for fm in FMS if fm in fms]):
        path = embeddings_dir / FILES[fm].format(split=split)
        if fm == "croma":
            # One file per cube, already (channel, season)
            files = sorted(path.glob("*_embedding.npz"))
            fm_ids = [f.name.split("_")[0] for f in files]
            values = np.stack([np.load(f)["arr_0"] for f in files])
        else:
            # A dict {id: (season, channel)}
            data = np.load(path, allow_pickle=True)
            assert not len(data["failed_files"]), f"{path} has failed cubes"
            data = data["embeddings"].item()
            fm_ids = sorted(data)
            values = np.stack([data[i] for i in fm_ids]).transpose(0, 2, 1)
        assert ids is None or fm_ids == ids, f"{fm}: cube ids differ from other FMs"
        assert values.shape[1:] == SIZES[fm], f"{path}: shape {values.shape}"
        ids = fm_ids
        out[fm] = torch.from_numpy(values).float()
    return ids, out
