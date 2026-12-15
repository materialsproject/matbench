"""MACE-MP-0 (pretrained on MPtrj bulk energies/forces; no exfoliation labels) re-stacking descriptors for 2D monolayers.
For each monolayer: E_mono (isolated, as given) and E_stack(d, shift) for the layer periodically re-stacked on itself with
interlayer gap d (Å, between outermost atomic planes) and lateral shift; binding = E_mono - E_stack per atom (meV/atom).
Single points, no relaxation. Deterministic; no targets. Cached by structure hash."""
import sys, os, pickle, warnings, numpy as np
ROOT = '/home/ubuntu/baku_matbench'
sys.path.append(f'{ROOT}/data/crys_pylib'); warnings.filterwarnings('ignore')
CACHE = f'{ROOT}/data/opus/jdft_mace_cache.pkl'
_calc = None
def calc():
    global _calc
    if _calc is None:
        import torch; torch.set_num_threads(int(os.environ.get('OPUS_TORCH_THREADS', '2')))
        from mace.calculators import mace_mp
        _calc = mace_mp(model='medium', default_dtype='float64', device='cpu')
    return _calc
DS = (1.8, 2.2, 2.6, 3.0, 3.5, 4.2); SHIFTS = ((0, 0), (0.5, 0.5), (1/3, 2/3), (0.5, 0))
def energy(cell, cart, nums):
    from ase import Atoms
    a = Atoms(numbers=nums, positions=cart, cell=cell, pbc=True); a.calc = calc()
    return a.get_potential_energy() / len(a)
def featurize_one(s):
    lat = s.lattice.matrix; best = None
    for idx in range(3):
        A = np.linalg.norm(np.cross(lat[(idx+1) % 3], lat[(idx+2) % 3])); d = s.lattice.volume / A
        o = np.sort(s.frac_coords[:, idx] % 1.0); g = np.diff(np.concatenate([o, [o[0]+1]])) * d
        if best is None or g.max() > best[0]:
            k = int(np.argmax(g)); best = (g.max(), idx, o[(k+1) % len(o)])
    _, idx, start = best
    i1, i2 = (idx+1) % 3, (idx+2) % 3
    a1, a2 = lat[i1], lat[i2]; nrm = np.cross(a1, a2); nrm /= np.linalg.norm(nrm)
    f = s.frac_coords.copy(); f[:, idx] = (f[:, idx] - start) % 1.0          # unwrap so layer is contiguous
    cart = f @ lat; h = cart @ nrm; cart = cart - np.outer(h.min(), nrm); h = h - h.min(); t = h.max()
    nums = [sp.Z for sp in s.species]
    out = {}
    try:
        cell0 = np.array([a1, a2, nrm * (t + 25.0)])
        e0 = energy(cell0, cart, nums)
        E = np.full((len(SHIFTS), len(DS)), np.nan)
        for i, (u, v) in enumerate(SHIFTS):
            for j, dd in enumerate(DS):
                E[i, j] = energy(np.array([a1, a2, u*a1 + v*a2 + nrm * (t + dd)]), cart, nums)
        B = (e0 - E) * 1000.0                                                    # meV/atom, >0 = binding
        out['mc_bind_max'] = np.nanmax(B); out['mc_bind_aa_max'] = np.nanmax(B[0])
        out['mc_bind_d30'] = np.nanmax(B[:, DS.index(3.0)]); out['mc_bind_d35'] = np.nanmax(B[:, DS.index(3.5)])
        out['mc_bind_d42'] = np.nanmax(B[:, DS.index(4.2)]); out['mc_bind_d22'] = np.nanmax(B[:, DS.index(2.2)])
        out['mc_dopt'] = DS[int(np.nanargmax(np.nanmax(B, 0)))]
        out['mc_shift_spread'] = np.nanmax(np.nanmax(B, 1)) - np.nanmin(np.nanmax(B, 1))
        out['mc_e_mono'] = e0
        out['mc_bind_asinh'] = np.arcsinh(out['mc_bind_max'] / 10.0)
    except Exception as ex:
        out['mc_fail'] = 1.0
    return out
_cache = None
def featurize(structs, save=True):
    import pandas as pd
    sys.path.insert(0, f'{ROOT}/runs'); from opus_jdft_feats import skey
    global _cache
    if _cache is None: _cache = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
    rows, new = [], 0
    for s in structs:
        k = skey(s)
        if k not in _cache:
            _cache[k] = featurize_one(s); new += 1
            if save and new % 25 == 0: pickle.dump(_cache, open(CACHE, 'wb'))
        rows.append(_cache[k])
    if new and save: pickle.dump(_cache, open(CACHE, 'wb'))
    return pd.DataFrame(rows).astype(float)
