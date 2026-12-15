"""Hamaker-sheet self-stacking dispersion descriptors for 2D monolayers (with vacuum). Deterministic, no targets.
Layer stacked on its own periodic image at contact distance D; atom i (lower layer) interacts with sheet of atom j
(upper layer, areal density 1/A) at height h: pi*C6/(2*A*h^4)."""
import numpy as np, warnings, pickle, os
from pymatgen.core import Element
warnings.filterwarnings("ignore")
CACHE = '/home/ubuntu/baku_matbench/data/opus/jdft_vdw_cache.pkl'
def _p(el, name, d):
    try:
        v = getattr(el, name); v = float(v) if v is not None else d
        return v if np.isfinite(v) else d
    except Exception: return d
def _ie(el):
    try: return float(el.ionization_energies[0])
    except Exception: return 10.0

def featurize_one(s):
    lat = s.lattice; best = None
    for idx in range(3):
        A = np.linalg.norm(np.cross(lat.matrix[(idx+1) % 3], lat.matrix[(idx+2) % 3]))
        d = lat.volume / A
        fr = s.frac_coords[:, idx] % 1.0; o = np.sort(fr)
        g = np.diff(np.concatenate([o, [o[0]+1]])) * d
        if best is None or g.max() > best[0]:
            k = int(np.argmax(g)); start = o[(k+1) % len(o)]
            best = (g.max(), idx, A, d, start)
    gmax, idx, A, d, start = best
    z = ((s.frac_coords[:, idx] - start) % 1.0) * d       # 0 = bottom surface
    t = z.max()                                            # thickness
    rv = np.array([_p(sp, 'van_der_waals_radius', 2.0) for sp in s.species])
    al = rv**3; ie = np.array([_ie(sp) for sp in s.species]); X = np.array([_p(sp, 'X', 2.0) for sp in s.species])
    n = len(s)
    dtop = t - z; dbot = z                                 # depth from top / bottom surface
    itop = np.argmin(dtop); ibot = np.argmin(dbot)
    f = {'h_thick': t, 'h_area_atom': A/n}
    C6 = 1.5*np.outer(al, al)*np.outer(ie, ie)/(ie[:, None]+ie[None, :])
    for nm, D in (('vdw', rv[itop]+rv[ibot] - 0.0), ('fix3', 3.0), ('vdw08', 0.8*(rv[itop]+rv[ibot]))):
        h = D + dtop[:, None] + dbot[None, :]
        E = np.pi*C6/(2*A*h**4)
        Eu = np.pi*np.outer(al, al)/(2*A*h**4)
        f[f'h_E_{nm}'] = E.sum()/n            # per atom
        f[f'h_Earea_{nm}'] = E.sum()/A        # per area (both)
        f[f'h_Eu_{nm}'] = Eu.sum()/n
        f[f'h_logE_{nm}'] = np.log(E.sum()/n)
        # within 1.5A surface shell only
        m1 = dtop < 1.5; m2 = dbot < 1.5
        f[f'h_Esurf_{nm}'] = E[np.ix_(m1, m2)].sum()/n
    # surface composition descriptors
    st = dtop < 1.0; sb = dbot < 1.0
    for nm, v in (('rv', rv), ('al', al), ('ie', ie), ('X', X)):
        f[f'h_surf_{nm}'] = 0.5*(v[st].mean() + v[sb].mean())
    f['h_surf_n_area'] = (st.sum() + sb.sum())/(2*A)
    f['h_frac_surf'] = (st.sum() + sb.sum())/(2*n)
    f['h_X_surf_minus_core'] = f['h_surf_X'] - X.mean()
    return f

_cache = None
def featurize(structs, save=True):
    import pandas as pd
    from opus_jdft_feats import skey
    global _cache
    if _cache is None:
        _cache = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
    rows, new = [], False
    for s in structs:
        k = skey(s)
        if k not in _cache: _cache[k] = featurize_one(s); new = True
        rows.append(_cache[k])
    if new and save: pickle.dump(_cache, open(CACHE, 'wb'))
    return pd.DataFrame(rows).astype(float)
