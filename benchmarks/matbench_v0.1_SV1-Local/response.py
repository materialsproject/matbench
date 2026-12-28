"""Predict a force response from one crystal. No target, ID or dataset argument."""

import numpy as np
import torch
from sv1 import static_solve, load_backbone
from geometry import make_ph, geometry, edges, asr, ideal_phi_mode, drift, recip
from nodes import node_fields

CM = 33.35640952


class SV1:
    def __init__(self, device="cpu"):
        self.device = device
        self.force = load_backbone(device).double()
        self.atom = load_backbone(device)

    @torch.no_grad()
    def response(self, structure):
        # Only the lattice, fractional coordinates and atomic numbers are used.
        numbers, lattice, fractional = structure
        ph = make_ph(numbers, lattice, fractional)
        g = geometry(ph)
        g["i"], g["j"], g["v"] = edges(g["x"], g["cell"])
        probes = g["ds"]
        u = np.zeros((1 + len(probes), len(g["z"]), 3))
        u[np.arange(len(probes)) + 1, probes[:, 0].astype(int)] = probes[:, 1:]

        def tensor(x, dtype=torch.double):
            return torch.as_tensor(x, dtype=dtype, device=self.device)

        z, i, j = [tensor(g[key], torch.long) for key in ("z", "i", "j")]
        f, _ = static_solve(z, i, j, tensor(g["v"]), tensor(u), self.force)
        fc = asr(ideal_phi_mode(ph, g, f.cpu().numpy()))
        if max(drift(fc), recip(fc)) > 1e-8:
            raise ValueError("Acoustic sum or reciprocity violation")
        return ph, g, fc

    @torch.no_grad()
    def atoms(self, ph, g, fc):
        p = g["p2s"]
        # The diagonal blocks of the predicted Hessian, mass-normalized.
        onsite = fc[p, p] / g["mass"][:, None, None]
        omega = (
            np.sqrt(np.maximum(np.linalg.eigvalsh(onsite), 0.001))
            * ph.unit_conversion_factor
            * CM
        )
        pick = np.isin(g["i"], p)
        i, j = [g["pid"][g[k][pick]] for k in ("i", "j")]
        arrays = [g["z"][p], i, j, g["v"][pick], np.zeros(len(p)), g["mass"], omega]
        b = [
            torch.as_tensor(
                a,
                device=self.device,
                dtype=torch.long if k in (0, 1, 2, 4) else torch.float32,
            )
            for k, a in enumerate(arrays)
        ]
        x = node_fields(self.atom, b)
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite atom descriptor")
        return x, b[-1][:, -1]

    def features(self, structure):
        return self.atoms(*self.response(structure))
