"""Our external SV1 harmonic backbone. No downstream statistics or benchmark I/O."""

import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np


def scatter(val, index, n):
    return val.new_zeros((n, *val.shape[1:])).index_add_(0, index, val)


def envelope(r):
    t = (r / 5.0).clamp(max=1.0)
    return (1 - t).pow(4) * (1 + t * (4 + t * (10 + 20 * t)))


def directions(u):
    # Real spherical harmonics up to order two. Each block has norm one.
    a, b, c = u.unbind(-1)
    s = math.sqrt(3)
    return torch.stack(
        (
            a * b * s,
            a * c * s,
            b * c * s,
            (a * a - b * b) * (0.5 * s),
            1.5 * c * c - 0.5,
        ),
        1,
    )


def mlp(in_dim, hidden, out, act=True, bias=True):
    chain = []
    for d in hidden:
        chain.extend([nn.Linear(in_dim, d, bias=bias), nn.SiLU()])
        in_dim = d
    chain.append(nn.Linear(in_dim, out, bias=bias))
    if act:
        chain.append(nn.SiLU())
    return nn.Sequential(*chain)


def init(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    if isinstance(m, nn.Embedding):
        torch.nn.init.normal_(m.weight, std=0.55)


class Radial(nn.Module):
    def __init__(self, rb=32, width=0.42):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.4, 5.0, rb))
        self.width = width

    def forward(self, v):
        r = v.square().sum(-1, keepdim=True).sqrt()
        u = v / r
        return u, torch.exp(-((r - self.centers) / self.width).square()), envelope(r)


class DensityBlock(nn.Module):
    """Separable two-body filters, contractions through l=2, scalar message propagation."""

    def __init__(self, d, rb, c):
        super().__init__()
        self.c = c
        self.d = d
        self.node = nn.Linear(d, 2 * d)
        self.r = mlp(rb, [d], d * 2, act=False)
        self.ang = nn.Linear(d, c, bias=False)
        self.lin = nn.Linear(d, d)
        self.update = mlp(2 * d + 3 * c, [2 * d, 2 * d], d, False)
        self.norm = nn.LayerNorm(d)
        self.a = nn.Linear(c, c, bias=False)

    def forward(self, h, i, j, R, C, harm):
        n = len(h)
        a, b = self.node(h).chunk(2, -1)
        e = self.r(R)
        gates, offset = e.chunk(2, -1)
        x = F.silu(a.index_select(0, i) + b.index_select(0, j) + offset) * gates
        x = x * C
        m = scatter(x, i, n)
        y = scatter(self.ang(x)[:, None, :] * harm[:, :, None], i, n)
        yy = y.square()
        angular = torch.cat(
            (yy[:, :3].sum(1), yy[:, 3:].sum(1), (self.a(y) * y).sum(1)), 1
        )
        return self.norm(h + self.update(torch.cat((h, self.lin(m), angular), 1)))


class DensityPotential(nn.Module):
    def __init__(self, d=128, depth=3, rb=32):
        super().__init__()
        self.rad = Radial(rb, 0.43)
        self.spec = nn.Embedding(101, d)
        self.blocks = nn.ModuleList(DensityBlock(d, rb, d // 4) for _ in range(depth))
        self.reg = mlp((depth + 1) * d, [2 * d], 2 * d)
        self.head = mlp(2 * d, [d, d // 2], 1, False)
        self.apply(init)
        with torch.no_grad():
            self.head[-1].weight.mul_(0.2)

    def forward(self, z, i, j, v):
        u, R, C = self.rad(v)
        harm = torch.cat((u, directions(u)), 1)
        x = [self.spec(z)]
        for op in self.blocks:
            x.append(op(x[-1], i, j, R, C, harm))
        h = self.reg(torch.cat(x, -1))
        return self.head(h).squeeze(-1), h


def bend_action(n, i, u, w, a, b, g, inv, details=False):
    # Shapes: edges x channels, atoms x channels. A, P are channelwise 3x3 moments.
    t = (u * w).sum(1, keepdim=True)
    x = (w - u * t) * inv
    d = x[:, None, :] + (b * t)[:, :, None] * u[:, None, :]
    uu = (u[:, :, None] * u[:, None, :]).reshape(-1, 9)
    A = scatter(a[:, :, None] * uu[:, None, :], i, n)
    P = scatter((a[:, :, None] * d)[:, :, :, None] * u[:, None, None, :], i, n)
    A = A.reshape_as(P)
    h = (A * g[:, :, None, None]).index_select(0, i)
    l = (P * g[:, :, None, None]).index_select(0, i)
    grad = a[:, :, None] * (
        (h * d[:, :, None, :]).sum(-1) + (l * u[:, None, :, None]).sum(2)
    )
    dt = (grad * u[:, None, :]).sum(-1)
    dw = grad.sum(1) * inv + u * ((b - inv) * dt).sum(-1, keepdim=True)
    if details:
        D = scatter((a[:, :, None] * d)[:, :, :, None] * d[:, :, None, :], i, n)
        energy = 0.5 * ((A * D + P * P.transpose(-1, -2)).sum((2, 3)) * g).sum(1)
        return dw, energy, d
    return dw


def rotate_pair(p, phase, adjoint=False):
    """Real and imaginary blocks of a complex Bloch amplitude."""
    re, im = p.chunk(2, 0)
    co, si = phase
    tail = (-1,) + (1,) * (p.ndim - 1)
    co, si = co.reshape(tail), si.reshape(tail)
    if adjoint:
        si = -si
    return torch.cat((co * re - si * im, si * re + co * im), dim=0)


def linked_stretch(n, i, j, u, a, b, s, m, coeff, details=False, phase=None):
    """Energy coupling the extensions of two adjacent coordination shells.

    s/m are unscaled scalar/vector moments of the elongations, with a leading
    site index and an independent right-hand-side index. A directed edge
    contributes 1/2 (A si sj + B mi.mj + C (mi.u)(mj.u)
                      + D (si (mj.u)-sj (mi.u))).
    No reverse-edge ordering convention or explicit four-site enumeration
    is required. Include both derivatives even for a periodic self image.
    """
    A, B, C, D = (p[:, None] for p in coeff.chunk(4, 1))
    c = A.size(-1)
    s = s[:, :, :c]
    m = m[:, :, :c]
    si, sj = s.index_select(0, i), s.index_select(0, j)
    mi, mj = m.index_select(0, i), m.index_select(0, j)
    # A neighbouring moment is defined in its own cell. Move it to the
    # centre of the edge and apply the adjoint to the returning derivative.
    if phase is not None:
        sj = rotate_pair(sj, phase)
        mj = rotate_pair(mj, phase)
    x = u[:, None, None, :]
    li = (mi * x).sum(-1)
    lj = (mj * x).sum(-1)
    down_s = A * si - D * li
    down_m = B[..., None] * mi + (C * li + D * si)[..., None] * x
    if phase is not None:
        down_s = rotate_pair(down_s, phase, True)
        down_m = rotate_pair(down_m, phase, True)
    ds = scatter(A * sj + D * lj, i, n) + scatter(down_s, j, n)
    dm = scatter(B[..., None] * mj + (C * lj - D * sj)[..., None] * x, i, n)
    dm = dm + scatter(down_m, j, n)
    radial = ds.index_select(0, i) * a[:, None, :c]
    vector = (dm.index_select(0, i) * x).sum(-1) * b[:, None, :c]
    dt = 0.5 * (radial + vector).sum(-1)
    if details:
        node = 0.5 * scatter(
            (
                A * si * sj
                + B * (mi * mj).sum(-1)
                + C * li * lj
                + D * (si * lj - sj * li)
            ).sum(-1),
            i,
            n,
        )
        return dt, node
    return dt


class Bending(nn.Module):
    def __init__(self, d=128, depth=3):
        super().__init__()
        # Depth 4 is the three-layer density model followed by one coupling
        # between neighboring centres. A zero link reproduces depth 3 exactly.
        self.connected = depth == 4
        self.core = DensityPotential(d, depth - int(self.connected))
        self.core.head.requires_grad_(False)
        c = self.c = 16
        k = self.k = 8
        self.node = nn.Sequential(nn.LayerNorm(2 * d), mlp(2 * d, [2 * d], d, False))
        self.elem = nn.Linear(d, d, bias=False)
        self.map = nn.Linear(d, 2 * d)
        self.rad = mlp(32, [d], 2 * d, False)
        self.normal = nn.LayerNorm(d)
        self.context = mlp(d, [d, 64], 32, False)
        self.coeff = nn.Linear(64, d, bias=False)
        self.final = mlp(d, [d, d], 2 + 3 * c + 2 * k, False)
        self.gates = mlp(d, [d], 3 * c + k, False)
        if self.connected:
            self.links = mlp(d, [64], 4 * k, False)
        for name, mod in self.named_children():
            if name != "core":
                mod.apply(init)
        with torch.no_grad():
            self.final[-1].bias[0] = 0.35
            self.final[-1].weight[1].mul_(0.08)
            self.final[-1].weight[2 : 2 + 3 * c].mul_(0.50)
            self.gates[-1].bias[3 * c :] = 0.12
            if self.connected:
                self.links[-1].weight.zero_()
                self.links[-1].bias.zero_()

    def extend(self, data):
        assert self.connected
        check = self.load_state_dict(data, strict=False)
        assert not check.unexpected_keys and set(check.missing_keys) == {
            "links." + p for p in self.links.state_dict()
        }
        assert all(
            not torch.count_nonzero(p).item() for p in self.links[-1].parameters()
        )

    def initialize(self, data):
        self.core.load_state_dict(data, strict=True)

    def fields(self, z, i, j, v):
        _, h = self.core(z, i, j, v)
        u, R, C = self.core.rad(v)
        inv = torch.rsqrt(v.square().sum(-1, keepdim=True))
        radial, gate = self.rad(R).chunk(2, -1)
        ctx = self.normal(self.node(h) + self.elem(self.core.spec(z)))
        a, b = self.map(ctx).chunk(2, -1)
        x = F.silu(a.index_select(0, i) + b.index_select(0, j) + radial) * gate
        Y = directions(u)
        N = len(z)
        q = self.context(x) * C
        f = scatter(q[:, :16, None] * u[:, None], i, N)
        m = scatter(q[:, 16:, None] * Y[:, None], i, N)
        aligned = torch.cat(
            (
                (f.index_select(0, i) * u[:, None]).sum(2),
                -(f.index_select(0, j) * u[:, None]).sum(2),
                (m.index_select(0, i) * Y[:, None]).sum(2),
                (m.index_select(0, j) * Y[:, None]).sum(2),
            ),
            dim=1,
        )
        env = x + self.coeff(aligned)
        raw = self.final(env)
        w = raw * C
        K, f0 = w[:, :2].unbind(1)
        stretch = w[:, 2 : 2 + 3 * self.c].chunk(3, 1)
        bend = w[:, 2 + 3 * self.c : -self.k]
        couple = 0.7 * torch.tanh(raw[:, -self.k :])
        sw, sg = self.gates(ctx).split((3 * self.c, self.k), 1)
        base = (h, u, Y, K * 4.0, f0, stretch, sw.chunk(3, 1), bend, couple, sg, inv)
        if self.connected:
            return (*base, 0.20 * torch.tanh(self.links(env)) * C)
        return base

    def harmonic(self, z, i, j, v, w, details=False, phase=None):
        n = len(z)
        fields = self.fields(z, i, j, v)
        h, u, Y, K, f, (a, b, c), (sa, sb, sc), bend, couple, g, inv = fields[:11]
        t = (u * w).sum(1, keepdim=True)
        s = scatter(a * t, i, n)
        m = scatter((b * t)[:, :, None] * u[:, None], i, n)
        q = scatter((c * t)[:, :, None] * Y[:, None], i, n)
        ds = s * sa
        dm = m * sb[:, :, None]
        dq = q * sc[:, :, None]
        gs = ds.index_select(0, i)
        gm = dm.index_select(0, i)
        gq = dq.index_select(0, i)
        dt = K[:, None] * t + (gs * a).sum(1, keepdim=True)
        dt += ((gm * u[:, None]).sum(-1) * b).sum(1, keepdim=True)
        dt += ((gq * Y[:, None]).sum(-1) * c).sum(1, keepdim=True)
        if self.connected:
            link = linked_stretch(
                n, i, j, u, a, b, s[:, None], m[:, None], fields[11], details, phase
            )
            dt = dt + (link[0] if details else link)
        angular = bend_action(n, i, u, w, bend, couple, g, inv, details)
        dw = dt * u + (angular[0] if details else angular)

        def net(x):
            return scatter(x, i, n) - scatter(x, j, n)

        p = net(dw)
        f0 = net(f[:, None] * u)
        if details:
            energy = (
                angular[1]
                + scatter(0.5 * K * t[:, 0].square(), i, n)
                + 0.5 * ((s * ds).sum(1) + (m * dm).sum((1, 2)) + (q * dq).sum((1, 2)))
            )
            if self.connected:
                energy = energy + link[1][:, 0]
            return p, f0, h, energy, dw
        return p, f0, h

    def forward(self, z, i, j, v):
        raise NotImplementedError("Use harmonic at the supplied reference.")


def vector_actions(stuff, mode, n, i, j, w, edges_only=False):
    # w has shape E x R x 3. Batch components are not contracted.
    h, u, Y, K, *rest = stuff
    t = (u[:, None] * w).sum(-1)
    if mode == "Quadratic":
        L, _, (a, b, c, d), (sa, sb, sc) = rest[:4]
        g = (
            b[:, None, :, None] * w[:, :, None, :]
            + (c[:, None] * t[:, :, None])[:, :, :, None] * u[:, None, None]
        )
        m = scatter(g, i, n) * sb[:, None, :, None]
        vg = m.index_select(0, i)
        v_term = (vg * b[:, None, :, None]).sum(2) + w * L[:, None, None]
    else:
        assert mode == "Bending"
        _, (a, c, d), (sa, sb, sc), bend, couple, g, inv = rest[:7]
        raw_m = scatter(
            (c[:, None] * t[:, :, None])[:, :, :, None] * u[:, None, None], i, n
        )
        m = raw_m * sb[:, None, :, None]
        vg = m.index_select(0, i)
        # Bending term: contract the 3x3 moments for several independent relative displacements.
        x = (w - u[:, None] * t[:, :, None]) * inv[:, None]
        change = (
            x[:, :, None, :]
            + (t[:, :, None] * couple[:, None])[:, :, :, None] * u[:, None, None]
        )
        uu = (u[:, :, None] * u[:, None, :]).reshape(-1, 9)
        A = scatter(bend[:, :, None] * uu[:, None, :], i, n).reshape(n, -1, 3, 3)
        P = scatter(
            (bend[:, None, :, None] * change)[:, :, :, :, None]
            * u[:, None, None, None, :],
            i,
            n,
        )
        U = (A * g[:, :, None, None]).index_select(0, i)
        V = (P * g[:, None, :, None, None]).index_select(0, i)
        grad = bend[:, None, :, None] * (
            (U[:, None] * change[:, :, :, None, :]).sum(-1)
            + (V * u[:, None, None, :, None]).sum(3)
        )
        z = (grad * u[:, None, None]).sum(-1)
        v_term = grad.sum(2) * inv[:, None] + u[:, None] * (
            (couple - inv)[:, None] * z
        ).sum(2, keepdim=True)
    raw_s = scatter(a[:, None] * t[:, :, None], i, n)
    s = raw_s * sa[:, None]
    q = (
        scatter((d[:, None] * t[:, :, None])[:, :, :, None] * Y[:, None, None], i, n)
        * sc[:, None, :, None]
    )
    dt = K[:, None] * t + (s.index_select(0, i) * a[:, None]).sum(2)
    dt += ((vg * u[:, None, None]).sum(-1) * c[:, None]).sum(-1)
    dt += ((q.index_select(0, i) * Y[:, None, None]).sum(-1) * d[:, None]).sum(-1)
    if mode == "Quadratic" and len(rest) == 5:
        raw_m = scatter(
            (c[:, None] * t[:, :, None])[:, :, :, None] * u[:, None, None], i, n
        )
    if (mode == "Bending" and len(rest) == 8) or (
        mode == "Quadratic" and len(rest) == 5
    ):
        dt = dt + linked_stretch(n, i, j, u, a, c, raw_s, raw_m, rest[-1])
    df = dt[:, :, None] * u[:, None] + v_term
    if edges_only:
        return df
    return scatter(df, i, n) - scatter(df, j, n)


def static_solve(z, i, j, v, U, net, limit=52000):
    mode = type(net).__name__
    assert mode in ("Quadratic", "Bending")
    pack = net.fields(z, i, j, v)
    h, u = pack[:2]
    f = pack[5 if mode == "Quadratic" else 4]
    n = len(z)
    f0 = scatter(f[:, None] * u, i, n) - scatter(f[:, None] * u, j, n)
    out = torch.empty_like(U)
    out[0] = f0
    chunk = max(1, min(20, limit // len(i)))
    for first in range(1, len(U), 2 * chunk):
        last = min(first + 2 * chunk, len(U))
        x = U[first:last:2].transpose(0, 1)
        dw = x.index_select(0, j) - x.index_select(0, i)
        response = vector_actions(pack, mode, n, i, j, dw).transpose(0, 1)
        out[first:last:2] = f0 + response
        out[first + 1 : last : 2] = f0 - response
    return out, h


def load_backbone(device="cpu"):
    from pathlib import Path
    import hashlib

    weights = Path(__file__).with_name("sv1_weights.npz")
    if (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        != "78c7b6f7f0bd23db037a2731b641fe4b85d4639c4f689fd55411d6b44bc2ffeb"
    ):
        raise ValueError("Unexpected backbone file")
    model = Bending(128, 4)
    with np.load(weights, allow_pickle=False) as src:
        model.load_state_dict(
            {k: torch.from_numpy(src[k]) for k in src.files}, strict=True
        )
    return model.requires_grad_(False).to(device).eval()
