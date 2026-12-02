"""Train the fusion autoencoder on the dev split, validate on the eval split, and export
the eval embeddings of the checkpoint with the lowest validation MSE for NeuCo-Bench.

Usage: python train.py OUTPUT_DIR [--sources FM ...] [--dropout P] [--l2 L] [--epochs N]
           [--seed S] [--save_checkpoints] [--lr_milestones F ...] [--embeddings_dir DIR]
           [--loss_weights inverse_variance|challenge] [--wandb_project NAME]

Writes to OUTPUT_DIR: config.json, train_log.csv (training and validation MSE per
epoch), checkpoint_best.pth, checkpoint_<epochs>_final.pth, checkpoint_best.csv (the
eval embeddings, in the NeuCo-Bench submission format) and, with --save_checkpoints,
checkpoint_<epoch>.pth every 5 epochs up to epoch 200 and every 50 epochs after that.
"""

import argparse
import json
import pathlib
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from embeddings import FMS, load_embeddings
from model import Autoencoder, Encoder

# Mean per-dimension variance of each FM's embeddings on the dev split
# (analysis/loss_weights.py). Each FM's reconstruction MSE is weighted by
# max_j var_j / var_fm.
VARIANCE = {
    "copernicus": 0.07994,
    "dofa": 0.06524,
    "croma": 0.09827,
    "prithvi": 0.02059,
    "scalemae": 0.06048,
}
# The hand-set weights of our challenge submission (--loss_weights challenge)
CHALLENGE_WEIGHTS = {
    "copernicus": 1.0,
    "dofa": 1.0,
    "croma": 0.5,
    "prithvi": 2.0,
    "scalemae": 0.75,
}
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EVAL_INTERVAL = 5


def set_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--sources", nargs="+", default=FMS, choices=FMS)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--seed", type=int, default=None, help="default: random")
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument(
        "--lr_milestones", type=float, nargs="*", default=[0.6, 0.9],
        help="fractions of the training steps after which the learning rate drops tenfold; none for a constant one",
    )
    parser.add_argument(
        "--embeddings_dir", type=pathlib.Path, default="data/embeddings"
    )
    parser.add_argument(
        "--loss_weights", choices=["inverse_variance", "challenge"], default="inverse_variance",
        help="per-FM weights of the reconstruction MSE: max_j var_j / var_fm (the paper's), or the "
        "hand-set weights of the challenge submission",
    )
    parser.add_argument("--wandb_project", default=None, help="optional W&B logging")
    args = parser.parse_args()
    out = args.output_dir

    # Save the arguments, with the seed, as JSON (paths as strings)
    if args.seed is None:
        args.seed = random.randint(0, 999_999_999)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(vars(args), default=str))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    if args.wandb_project:
        import wandb

        wandb.init(project=args.wandb_project, name=out.name, config=config)

    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model and data
    _, train_x = load_embeddings(args.embeddings_dir, "dev", args.sources)
    val_ids, val_x = load_embeddings(args.embeddings_dir, "eval", args.sources)
    fms = list(train_x)  # the encoder's input order
    input_dim = sum(v[0].numel() for v in train_x.values())
    encoder = Encoder(input_dim, dropout=args.dropout)
    model = Autoencoder(encoder).to(device)
    train_x = {k: v.to(device) for k, v in train_x.items()}
    val_x = {k: v.to(device) for k, v in val_x.items()}
    if args.loss_weights == "challenge":
        loss_weights = {fm: CHALLENGE_WEIGHTS[fm] for fm in fms}
    else:
        loss_weights = {fm: max(VARIANCE.values()) / VARIANCE[fm] for fm in fms}
    print(f"Inputs {fms}, loss weights {loss_weights}")

    # The loaders yield one tensor per FM, in the order of fms
    train_loader = DataLoader(
        TensorDataset(*train_x.values()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(TensorDataset(*val_x.values()), batch_size=8)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=args.l2
    )
    milestones = [int(len(train_loader) * args.epochs * m) for m in args.lr_milestones]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones, gamma=0.1
    )

    log = [{"epoch": e} for e in range(args.epochs + 1)]  # epochs trained so far
    best_mse = float("inf")
    for epoch in tqdm(range(args.epochs + 1), desc="Training", smoothing=0):
        # Validate every EVAL_INTERVAL epochs and at the end; keep the best checkpoint
        if epoch % EVAL_INTERVAL == 0 or epoch == args.epochs:
            model.eval()
            mse = {fm: torch.tensor(0.0, device=device) for fm in fms}
            with torch.no_grad():
                for batch in val_loader:
                    x = dict(zip(fms, batch))
                    reconstruction = model(x)
                    for fm in fms:
                        mse[fm] += F.mse_loss(reconstruction[fm], x[fm])
            mse = {fm: m.item() / len(val_loader) for fm, m in mse.items()}
            val_mse = sum(loss_weights[fm] * m for fm, m in mse.items())
            log[epoch]["val_mse"] = val_mse
            log[epoch] |= {f"val_mse_{fm}": m for fm, m in mse.items()}
            tqdm.write(f"Epoch {epoch} | validation MSE {val_mse:.5f}")
            if val_mse < best_mse:
                best_mse = val_mse
                torch.save(model.state_dict(), out / "checkpoint_best.pth")
        # Intermediate checkpoints every 5 epochs up to epoch 200, then every 50
        if args.save_checkpoints and epoch % (5 if epoch <= 200 else 50) == 0:
            torch.save(model.state_dict(), out / f"checkpoint_{epoch}.pth")
        if args.wandb_project:
            wandb.log(log[epoch])
        if epoch == args.epochs:
            break

        # Train one epoch
        model.train()
        losses = []
        for batch in train_loader:
            x = dict(zip(fms, batch))
            reconstruction = model(x)
            loss = sum(
                loss_weights[fm] * F.mse_loss(reconstruction[fm], x[fm]) for fm in x
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is {loss.item()} in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            losses.append(loss.item())
        log[epoch + 1]["train_mse"] = np.mean(losses)

    torch.save(model.state_dict(), out / f"checkpoint_{args.epochs}_final.pth")
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)

    # Export the eval embeddings of the best checkpoint
    best = out / "checkpoint_best.pth"
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        embeddings = [
            encoder(dict(zip(fms, batch))).cpu().numpy().astype(np.float16)
            for batch in val_loader
        ]
    submission = pd.DataFrame(np.concatenate(embeddings))
    submission.insert(0, "id", val_ids)
    submission.to_csv(out / "checkpoint_best.csv", index=False)
    print(f"Wrote {out / 'checkpoint_best.csv'}")
    if args.wandb_project:
        wandb.finish()


if __name__ == "__main__":
    main()
