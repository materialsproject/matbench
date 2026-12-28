"""Atomic features of the pretrained model and the local on-site force response."""

import torch
from sv1 import scatter, envelope


def node_fields(net, b):
    z, i, j, v, idx, m, onsite = b
    h, u, Y, K, f0, (a, c, d), (sa, sb, sc), bend, couple, g, inv, link = net.fields(
        z, i, j, v
    )
    n = len(z)
    cut = envelope(v.norm(dim=1, keepdim=True))
    F = torch.cat([K[:, None], f0[:, None], a, c, d, bend, couple * cut, link], dim=1)
    # The on-site blocks in b are the unadapted predictions at the reference geometry, with no downstream update.
    h0 = net.core.head(h)
    x = torch.cat(
        [
            h,
            h0,
            sa,
            sb,
            sc,
            g,
            scatter(F, i, n),
            scatter(F.square(), i, n).add(1.0e-7).sqrt(),
            scatter(cut, i, n),
            scatter(cut * inv, i, n),
            scatter(cut * m[j, None].log(), i, n),
            m.log()[:, None],
            onsite.log(),
        ],
        dim=1,
    )
    return x


def reduce_max(x, idx, n):
    return x.new_full((n,), -float("inf")).scatter_reduce_(
        0, idx, x, reduce="amax", include_self=True
    )


def normalizer(x, lo=1.0e-5):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(lo)


def normed(x, stats, clip=6):
    return ((x - stats[0]) / stats[1]).clamp(-clip, clip)
