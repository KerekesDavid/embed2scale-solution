import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Concatenated FM embeddings -> layer norm -> two-layer GELU MLP -> 1024 dims."""

    def __init__(self, input_dim, dropout=0.1, hidden_dim=2048, output_dim=1024):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        # x: {fm: (batch, channel, season)}, concatenated in the dict's order
        return self.net(torch.cat([v.flatten(1) for v in x.values()], dim=1))


class Autoencoder(nn.Module):
    """The encoder with a single linear decoder that reconstructs every FM embedding."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.net = nn.Linear(encoder.output_dim, encoder.input_dim)

    def forward(self, x):
        reconstruction = self.net(self.encoder(x))
        parts = reconstruction.split([v[0].numel() for v in x.values()], dim=1)
        return {k: part.reshape(v.shape) for (k, v), part in zip(x.items(), parts)}
