"""SV1-Local. Only outer TRAIN scalar labels enter the head fit."""

import math
import numpy as np
import torch
from torch import nn
from sv1 import scatter
from nodes import normalizer, normed, reduce_max

SEED = 17
EPOCHS = (20, 50, 80, 100)


class PeakHead(nn.Module):
    """Use each atom's own highest on-site frequency as a reference scale."""

    def __init__(self, width):
        super().__init__()
        self.atom = nn.Sequential(
            nn.Linear(width, 160), nn.SiLU(), nn.Linear(160, 80), nn.SiLU()
        )
        self.out = nn.Sequential(nn.Linear(160, 80), nn.SiLU(), nn.Linear(80, 1))
        with torch.no_grad():
            self.out[-1].weight.mul_(0.12)
            self.out[-1].bias.fill_(0.1)

    def forward(self, x, onsite, idx, stats, count):
        h = self.atom(normed(x, stats, 5.0))
        size = scatter(torch.ones_like(onsite), idx, count)
        mean = scatter(h, idx, count) / size[:, None]
        shift = self.out(torch.cat((h, mean[idx]), dim=1)).squeeze(-1)
        y = ((onsite / 360.0).log() + shift).clamp(-4.0, 3.0)
        # Normalized soft maximum does not depend on primitive-cell replication.
        top = reduce_max(y, idx, count)
        v = scatter(((y - top[idx]) * 12.0).exp(), idx, count)
        return 360.0 * (top + (v / size).log() / 12.0).exp()


def apply(head, stats, rows, indices):
    selected = [rows[i] for i in indices]
    x = torch.cat([row[0] for row in selected])
    scale = torch.cat([row[1] for row in selected])
    ix = np.repeat(np.arange(len(indices)), [len(row[0]) for row in selected])
    return head(x, scale, torch.as_tensor(ix, device=x.device), stats, len(indices))


@torch.no_grad()
def forecast(model, rows):
    head, stats = model
    head.eval()
    positions = np.arange(len(rows))
    out = [
        apply(head, stats, rows, positions[start : start + 80]).cpu().double().numpy()
        for start in range(0, len(rows), 80)
    ]
    return np.concatenate(out)


def archive(model, path):
    head, (mean, sd) = model
    record = dict(head.state_dict(), mean=mean, sd=sd)
    np.savez_compressed(
        path, **{k: v.detach().cpu().numpy() for k, v in record.items()}
    )


def load(path, device):
    with np.load(path, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]).to(device) for k in data.files}
    stats = state.pop("mean"), state.pop("sd")
    head = PeakHead(len(stats[0])).to(device)
    head.load_state_dict(state, strict=True)
    return head.eval(), stats


def trial(train, y, valid, epochs):
    """Fit the scale on train atoms only. A fresh head and optimizer for every split."""
    stats = normalizer(torch.cat([r[0] for r in train]), 3e-4)
    device = stats[0].device
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    torch.manual_seed(SEED)
    head = PeakHead(len(stats[0])).to(device)
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=0.002,
        weight_decay=0.001,
        betas=(0.9, 0.99),
        fused=device.type == "cuda",
    )
    rng = np.random.default_rng(SEED)
    predictions = {}
    for e in range(1, max(epochs) + 1):
        head.train()
        # Warm-up uses the 1-based epoch. The original cosine starts at zero.
        opt.param_groups[0]["lr"] = (
            0.002
            * min(e / 3.0, 1.0)
            * (0.045 + 0.955 * 0.5 * (1.0 + math.cos(math.pi * (e - 1) / 100)))
        )
        order = rng.permutation(len(train))
        for start in range(0, len(train), 64):
            ii = order[start : start + 64]
            diff = apply(head, stats, train, ii) - labels[ii]
            loss = (torch.sqrt(1.0 + (diff / 9.0).square()) - 1.0).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
        if e in epochs and valid:
            predictions[e] = forecast((head, stats), valid)
    return (head, stats), predictions


def fit(train, y):
    """Select one epoch with inner OOF MAE using all 1,012 training rows, then refit."""
    y = np.asarray(y, dtype=float)
    if (len(train), len(y)) != (1012, 1012) or not np.isfinite(y).all():
        raise ValueError("Expected exactly 1012 training materials")
    idx = np.arange(len(train))
    losses = {e: [] for e in EPOCHS}
    for held in np.array_split(np.random.default_rng(SEED).permutation(idx), 3):
        tr = np.setdiff1d(idx, held)
        held.sort()
        assert set(tr).isdisjoint(held)
        _, val = trial([train[i] for i in tr], y[tr], [train[i] for i in held], EPOCHS)
        for e, p in val.items():
            losses[e].extend(np.abs(p - y[held]).tolist())
    scores = {e: float(np.mean(l)) for e, l in losses.items()}
    choice = min(EPOCHS, key=scores.get)
    model, _ = trial(train, y, [], [choice])
    return model, dict(chosen_epoch=choice, inner_MAE=scores)
