"""Residual 1-D CNN for IMU action classification.

Architecture is the IMU expert from the original PG-MoE project
(stem conv + 3 residual blocks, 4 stride-2 stages: 192 -> 12 time steps,
temporal mean-pool, LayerNorm + linear head). Added: dropout before the head.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    def __init__(self, in_c, out_c, kernel=5, stride=1):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel, stride=stride, padding=pad),
            nn.BatchNorm1d(out_c), nn.ReLU(inplace=True),
            nn.Conv1d(out_c, out_c, kernel, padding=pad), nn.BatchNorm1d(out_c),
        )
        self.shortcut = (nn.Identity() if stride == 1 and in_c == out_c else
                         nn.Sequential(nn.Conv1d(in_c, out_c, 1, stride=stride),
                                       nn.BatchNorm1d(out_c)))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class IMUCNN(nn.Module):
    def __init__(self, num_classes=27, d_model=256, in_channels=6, dropout=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            ResidualBlock1D(64, 128, 5, 2),
            ResidualBlock1D(128, 256, 5, 2),
            ResidualBlock1D(256, d_model, 3, 2),
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):  # x: (B, 6, L)
        h = self.encoder(x).mean(dim=2)
        return self.head(self.drop(self.norm(h)))


# ------------------------------------------------------------- augmentation

def augment(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Label-preserving perturbations on standardized (B, 6, L) batches:
    per-sample amplitude scaling, Gaussian jitter and a small circular time shift."""
    B, C, L = xb.shape
    scale = 1 + 0.1 * torch.randn(B, C, 1, generator=gen)
    noise = 0.05 * torch.randn(B, C, L, generator=gen)
    out = xb * scale + noise
    shifts = torch.randint(-10, 11, (B,), generator=gen)
    return torch.stack([torch.roll(o, int(s), dims=1) for o, s in zip(out, shifts)])


# ------------------------------------------------------------- training

def train_cnn(X, y, *, epochs, seed, augment_data=True, lr=1e-3, weight_decay=1e-4,
              batch_size=32, dropout=0.3, X_val=None, y_val=None):
    """Train from scratch for a fixed number of epochs.

    No early stopping on any held-out set: the epoch count is a hyper-parameter
    chosen beforehand by cross-validation on training subjects only.
    If X_val is given, validation accuracy is *recorded* each epoch (for the
    model-selection curves) but never used to pick weights.
    Returns (model, history) where history[e] = val accuracy after epoch e+1.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = IMUCNN(dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    Xt = torch.as_tensor(X)
    yt = torch.as_tensor(y, dtype=torch.long)
    n = len(Xt)
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:
                continue
            xb = Xt[idx]
            if augment_data:
                xb = augment(xb, gen)
            opt.zero_grad()
            loss = crit(model(xb), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
        if X_val is not None:
            acc = (predict_proba(model, X_val).argmax(1) == np.asarray(y_val)).mean()
            history.append(float(acc))
    return model, history


@torch.no_grad()
def predict_proba(model, X, batch_size=256):
    model.eval()
    out = []
    Xt = torch.as_tensor(X)
    for i in range(0, len(Xt), batch_size):
        out.append(torch.softmax(model(Xt[i:i + batch_size]), dim=1).numpy())
    return np.concatenate(out)
