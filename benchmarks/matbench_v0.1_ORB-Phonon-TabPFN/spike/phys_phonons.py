"""P2 phonon features: finite-displacement supercell DOS with ORB-v3-conservative-inf-omat.

Usage: phys_phonons.py TASK [--limit N] [--start I --stop J] [--sanity]
TASK = "ext_phonons" reads spike/out/ext_phonons_structs.extxyz (a separate external set for blind validation) instead of
matbench; no target is read for it and --sanity is refused. No computation differs between the two sources.
Output: spike/out/{TASK}_phys_phonon.parquet (index = matbench ids), written every 50 structures, resume-safe.
Label-free: targets are only read when --sanity is given (prints a Spearman on the processed rows; sanity check only).

Per structure: [primitive reduce (no idealize)] -> fixed-cell LBFGS (fmax 0.01, 20 steps, maxstep 0.04; revert if
moved > 0.3 A or failed) -> phonopy +-0.01 A displacements in a diagonal supercell (target 10 A heights, max rep 4,
<=128 atoms) -> mean-subtracted forces -> force constants + symmetrize -> Gamma-centred 12^3 mesh ->
DOS (1 cm-1 grid, sigma 5 cm-1, mesh-weighted) -> last accepted peak (prominence >= 1% of max, distance 10 cm-1).
If the primitive cell has > 128 atoms: P1 (Gamma Hessian on the primitive cell) with fallback_p1=1.
"""
import argparse, sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import phys_common as pc
import numpy as np, pandas as pd
from scipy.signal import find_peaks

THZ_TO_CM = 33.35641
D_DISP = 0.01        # A
TARGET_H = 10.0      # A
MAX_REP = 4
MAX_ATOMS = 128
MESH = [12, 12, 12]
SIGMA = 5.0          # cm-1
IMAG_TOL = -10.0     # cm-1
NAN = float("nan")


def primitive_atoms(atoms):
    import spglib
    from ase import Atoms
    try:
        res = spglib.standardize_cell((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
                                      to_primitive=True, no_idealize=True, symprec=1e-3)
    except Exception:
        res = None
    if res is None or len(res[2]) >= len(atoms):
        return atoms, 0
    lat, pos, num = res
    return Atoms(numbers=num, scaled_positions=pos, cell=lat, pbc=True), 1


def choose_repeat(cell, nat):
    V = abs(np.linalg.det(cell)); a, b, c = cell
    h = np.array([V / np.linalg.norm(np.cross(b, c)), V / np.linalg.norm(np.cross(c, a)),
                  V / np.linalg.norm(np.cross(a, b))])
    rep = np.clip(np.ceil(TARGET_H / h - 1e-9), 1, MAX_REP).astype(int)
    while nat * rep.prod() > MAX_ATOMS:
        cand = [i for i in range(3) if rep[i] > 1]
        if not cand:
            break
        rep[max(cand, key=lambda i: rep[i] * h[i])] -= 1
    return rep, float((rep * h).min())


def relax(atoms, calc):
    """Fixed-cell LBFGS. Returns (atoms_out, info). Reverts to the input coordinates on failure / > 0.3 A move."""
    from ase.optimize import LBFGS
    from ase.geometry import find_mic
    a = atoms.copy(); a.calc = calc
    info = dict(fmax_init=NAN, fmax_final=NAN, relax_converged=0, relax_reverted=0, relax_maxdisp=NAN, calls=1)
    f0 = a.get_forces(); info["fmax_init"] = float(np.linalg.norm(f0, axis=1).max())
    try:
        opt = LBFGS(a, maxstep=0.04, logfile=None)
        opt.run(fmax=0.01, steps=20)
        info["calls"] += opt.nsteps + 1
        d, _ = find_mic(a.positions - atoms.positions, atoms.cell, pbc=True)
        info["relax_maxdisp"] = float(np.linalg.norm(d, axis=1).max())
        ff = a.get_forces(); fm = float(np.linalg.norm(ff, axis=1).max())
        info["fmax_final"] = fm
        bad = (not np.isfinite(fm)) or info["relax_maxdisp"] > 0.3 or fm > info["fmax_init"]
        info["relax_converged"] = int(fm <= 0.01)
    except Exception:
        bad = True
    if bad:
        info["relax_reverted"] = 1
        info["fmax_final"] = info["fmax_init"]
        info["relax_converged"] = int(info["fmax_init"] <= 0.01)
        return atoms, info
    a.calc = None
    return a, info


def dos_features(freq, w):
    """freq (nq, nm) in cm-1, w (nq,) multiplicities."""
    W = np.repeat(np.asarray(w, float)[:, None], freq.shape[1], 1).ravel()
    W = W / W.sum(); f = freq.ravel()
    out = {}
    out["wmax_mesh"] = float(f.max()); out["fmin"] = float(f.min())
    imag = f < IMAG_TOL
    out["imag_frac"] = float(W[imag].sum())
    out["severe_instab"] = int(f.min() < -100 or out["imag_frac"] > 0.10)
    fp = np.clip(f[~imag], 0, None); wp = W[~imag]; wp = wp / wp.sum()
    order = np.argsort(fp); fs, ws = fp[order], wp[order]; cdf = np.cumsum(ws)
    for name, q in (("q90", .90), ("q95", .95), ("q99", .99), ("q995", .995)):
        out[name] = float(fs[min(np.searchsorted(cdf, q), len(fs) - 1)])
    mean = float((fp * wp).sum())
    out["mean"] = mean; out["std"] = float(np.sqrt(((fp - mean) ** 2 * wp).sum()))
    out["rms"] = float(np.sqrt((fp ** 2 * wp).sum()))
    out["frac_hi"] = float(wp[fp > 0.8 * out["wmax_mesh"]].sum())
    # DOS: 1 cm-1 grid, linear binning then Gaussian sigma 5 cm-1
    x0 = -30.0; n = int(np.ceil(fp.max() - x0)) + 30 + int(5 * SIGMA) + 2
    hist = np.zeros(n); pos = fp - x0; i0 = np.floor(pos).astype(int); fr = pos - i0
    np.add.at(hist, i0, wp * (1 - fr)); np.add.at(hist, i0 + 1, wp * fr)
    t = np.arange(-int(5 * SIGMA), int(5 * SIGMA) + 1); k = np.exp(-0.5 * (t / SIGMA) ** 2); k /= k.sum()
    dos = np.convolve(hist, k, mode="same")
    pk, _ = find_peaks(dos, prominence=0.01 * dos.max(), distance=10)
    grid = x0 + np.arange(n)
    out["no_peak"] = int(len(pk) == 0)
    out["last_peak"] = float(grid[pk[-1]]) if len(pk) else out["q995"]
    out["no_second_peak"] = int(len(pk) < 2)
    out["second_last_peak"] = float(grid[pk[-2]]) if len(pk) >= 2 else NAN
    out["n_peaks"] = int(len(pk))
    out["tail"] = out["wmax_mesh"] - out["last_peak"]
    out["peak_gap"] = out["last_peak"] - out["second_last_peak"] if len(pk) >= 2 else NAN
    return out


def p1_gamma(atoms, calc):
    """Gamma-point Hessian on the (primitive) cell: returns frequencies in cm-1 and number of force calls."""
    n = len(atoms); H = np.zeros((3 * n, 3 * n)); calls = 0
    for i in range(n):
        for c in range(3):
            fs = []
            for s in (+1, -1):
                a = atoms.copy(); a.positions[i, c] += s * D_DISP; a.calc = calc
                fs.append(a.get_forces().ravel()); calls += 1
            H[:, 3 * i + c] = -(fs[0] - fs[1]) / (2 * D_DISP)
        pc.rss_check()
    H = (H + H.T) / 2
    T = np.tile(np.eye(3), (n, 1)); P = np.eye(3 * n) - T @ np.linalg.inv(T.T @ T) @ T.T
    H = P @ H @ P
    m = np.repeat(atoms.get_masses(), 3)
    lam = np.linalg.eigvalsh(H / np.sqrt(np.outer(m, m)))
    return 521.47 * np.sign(lam) * np.sqrt(np.abs(lam)), calls


def process(struct, calc):
    from ase import Atoms
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    import spglib
    atoms0 = pc.to_atoms(struct)
    prim, prim_red = primitive_atoms(atoms0)
    nat = len(prim)
    row = dict(nat_prim=nat, prim_reduced=prim_red, fallback_p1=0)
    if nat > MAX_ATOMS:
        if nat > 300:
            raise ValueError(f"primitive cell {nat} atoms too large even for P1")
        rel, info = relax(prim, calc)
        freq, calls = p1_gamma(rel, calc)
        row.update(fallback_p1=1, wmax_gamma=float(freq.max()), fmin=float(freq.min()),
                   fmax_init=info["fmax_init"], fmax_final=info["fmax_final"],
                   relax_converged=info["relax_converged"], relax_reverted=info["relax_reverted"],
                   relax_maxdisp=info["relax_maxdisp"], n_force_calls=info["calls"] + calls, status="ok_p1fallback")
        return row
    rel, info = relax(prim, calc)
    rep, hmin = choose_repeat(rel.cell.array, nat)
    sg = spglib.get_symmetry_dataset((rel.cell.array, rel.get_scaled_positions(), rel.numbers), symprec=1e-3)
    unit = PhonopyAtoms(symbols=rel.get_chemical_symbols(), cell=rel.cell.array,
                        scaled_positions=rel.get_scaled_positions())
    ph = Phonopy(unit, supercell_matrix=np.diag(rep), primitive_matrix=np.eye(3), symprec=1e-3)
    ph.generate_displacements(distance=D_DISP, is_plusminus=True)
    scs = ph.supercells_with_displacements
    forces = []
    for sc in scs:
        a = Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
        a.calc = calc
        f = np.array(a.get_forces(), dtype=float); f -= f.mean(axis=0, keepdims=True)
        forces.append(f); pc.rss_check()
    ph.forces = np.array(forces)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_mesh(MESH, is_gamma_center=True, with_eigenvectors=False)
    md = ph.get_mesh_dict()
    freq = np.asarray(md["frequencies"]) * THZ_TO_CM
    ig = int(np.argmin(np.linalg.norm(md["qpoints"], axis=1)))
    row.update(dos_features(freq, md["weights"]))
    row.update(wmax_gamma=float(freq[ig].max()), fmax_init=info["fmax_init"], fmax_final=info["fmax_final"],
               relax_converged=info["relax_converged"], relax_reverted=info["relax_reverted"],
               relax_maxdisp=info["relax_maxdisp"], rep_a=int(rep[0]), rep_b=int(rep[1]), rep_c=int(rep[2]),
               min_height=hmin, nat_super=int(nat * rep.prod()), n_disp=len(scs),
               n_force_calls=info["calls"] + len(scs), spacegroup=int(sg.number) if sg is not None else -1,
               n_mesh_q=int(freq.shape[0]), status="ok")
    return row


def load_ext_task(path=None):
    """External set: a minimal task-like object with .df (index = ids, column 'structure' = pymatgen Structure). No labels."""
    import os
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor
    path = path or os.path.join(pc.OUT, "ext_phonons_structs.extxyz")
    ats = read(path, index=":")
    df = pd.DataFrame({"structure": [AseAtomsAdaptor.get_structure(a) for a in ats]},
                      index=pd.Index([a.info["id"] for a in ats], name="id"))
    return type("ExtTask", (), {"df": df})()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("--limit", type=int); ap.add_argument("--start", type=int)
    ap.add_argument("--stop", type=int); ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()
    torch = pc.init_torch()
    if a.task == "ext_phonons":
        if a.sanity:
            sys.exit("--sanity is not allowed for ext_phonons (blind validation)")
        task = load_ext_task()
    else:
        task = pc.load_task(a.task)
    ids = pc.select_ids(task, a.limit, a.start, a.stop)
    calc = pc.make_calc()
    pc.rss_check()
    out = f"{pc.OUT}/{a.task}_phys_phonon.parquet"
    df, aborted, el = pc.run_chunked(task, ids, out, process, calc, "phonons")
    nf = pc.summary("phonons", df, aborted, el)
    if a.sanity and len(df) > 2:
        from scipy.stats import spearmanr
        y = task.df.loc[df.index, task.df.columns[-1]].astype(float)
        for col in ("last_peak", "wmax_mesh", "q99", "wmax_gamma"):
            ok = df[col].notna()
            print(f"SANITY spearman({col}, target) n={int(ok.sum())}: {spearmanr(df.loc[ok, col], y[ok])[0]:.3f}")
        print("target col:", task.df.columns[-1])
    sys.exit(3 if aborted else 0)


if __name__ == "__main__":
    main()
