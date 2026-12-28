"""Per-structure finite-displacement operations, in angstrom and eV."""

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.optimization.neighbors import find_points_in_spheres


def make_ph(numbers, lattice, frac_coords):
    z = np.asarray(numbers)
    f = np.asarray(frac_coords, float)
    a = np.asarray(lattice, float)
    if (
        z.ndim != 1
        or not len(z)
        or z.dtype.kind not in "iu"
        or min(z) < 1
        or max(z) > 118
    ):
        raise ValueError("atoms")
    if (
        a.shape != (3, 3)
        or not np.isfinite(a).all()
        or np.linalg.det(a) <= 1e-10
        or f.shape != (len(z), 3)
        or not np.isfinite(f).all()
    ):
        raise ValueError("invalid primitive cell")
    rep = np.maximum(1, np.ceil(10 / np.linalg.norm(a, axis=1)).astype(int))
    if len(z) * np.prod(rep) > 512:
        raise ValueError("outside validated supercell limit")
    cell = PhonopyAtoms(numbers=z, cell=a, scaled_positions=f)
    ph = Phonopy(
        cell,
        supercell_matrix=rep,
        primitive_matrix="P",
        symprec=1e-5,
        calculator="vasp",
    )
    if (
        ph.nac_params is not None
        or len(ph.primitive) != len(z)
        or not np.array_equal(ph.primitive.numbers, z)
    ):
        raise ValueError("primitive or NAC mismatch")
    return ph


def geometry(ph, disps=True):
    p = ph.primitive
    s = ph.supercell
    pid = np.array([p.p2p_map[i] for i in p.s2p_map], int)
    ret = dict(
        z=s.numbers,
        cell=s.cell,
        x=s.positions,
        prim=p.cell,
        frac=p.scaled_positions,
        mass=p.masses,
        pid=pid,
        p2s=p.p2s_map,
    )
    if disps:
        ph.generate_displacements(distance=0.002, is_plusminus=True)
        d = np.array(ph.displacements)
        assert np.array_equal(d[::2, 0], d[1::2, 0]) and np.allclose(
            d[::2, 1:], -d[1::2, 1:], atol=1e-10
        )
        ret.update(ds=d)
    return ret


def edges(x, cell, r=5.04):
    i, j, t, d = find_points_in_spheres(
        x, x, r, np.ones(3, dtype=np.int64), cell, tol=1.0e-10
    )
    keep = (i != j) | np.any(t != 0, axis=1)
    i = i[keep]
    j = j[keep]
    t = t[keep]
    d = d[keep]
    v = x[j] - x[i] + t @ cell
    assert len(i) % 2 == 0 and len(i) > 0 and d.min() > 0.35
    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), d, atol=1.0e-8)
    return i.astype("i4"), j.astype("i4"), v


def asr(x):
    # Orthogonal projection onto symmetric, translation-free Hessians P K_s P.
    x = 0.5 * (x + x.transpose(1, 0, 3, 2))
    x -= x.mean(0, keepdims=True)
    x -= x.mean(1, keepdims=True)
    return x


def drift(x):
    return float(abs(x.sum(axis=1)).max())


def recip(x):
    return float(abs(x - x.transpose(1, 0, 3, 2)).max())


def ideal_phi_mode(pho, z, f):
    assert np.allclose(pho.displacements, z["ds"], rtol=0, atol=1e-9)
    assert f.shape == (len(z["ds"]) + 1, len(z["z"]), 3)
    pho.produce_force_constants(
        forces=f[1:] - f[0:1], fc_calculator="traditional", show_drift=False
    )
    return pho.force_constants.copy()
