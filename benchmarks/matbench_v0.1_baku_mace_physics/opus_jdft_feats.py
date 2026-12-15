"""Deterministic structure/composition features for matbench_jdft2d (no targets). Cached by structure hash."""
import numpy as np, pandas as pd, warnings, hashlib, os, pickle
from pymatgen.core import Element
warnings.filterwarnings("ignore")
CACHE = '/home/ubuntu/baku_matbench/data/opus/jdft_feat_cache.pkl'

def skey(s):
    return hashlib.md5((str(s.lattice.matrix.round(5).tolist()) + str([(sp.symbol, list(np.round(fc, 5))) for sp, fc in zip(s.species, s.frac_coords)])).encode()).hexdigest()

def _prop(el, name, default=np.nan):
    try:
        v = getattr(el, name); return float(v) if v is not None else default
    except Exception:
        return default

def gaps_along(s, idx):
    """Gap analysis along reciprocal lattice direction idx (planes spanned by other two vectors)."""
    lat = s.lattice
    d = lat.volume / np.linalg.norm(np.cross(lat.matrix[(idx+1) % 3], lat.matrix[(idx+2) % 3]))  # interplanar spacing
    f = np.sort(s.frac_coords[:, idx] % 1.0)
    order = np.argsort(s.frac_coords[:, idx] % 1.0)
    g = np.diff(np.concatenate([f, [f[0]+1]])) * d   # gaps (A), gap i between atom order[i] and order[i+1]
    return d, f, g, order

def geom_feats(s):
    out = {}
    best = None
    for idx in range(3):
        d, f, g, order = gaps_along(s, idx)
        out[f'maxgap_{idx}'] = g.max()
        if best is None or g.max() > best[2].max(): best = (idx, d, g, order)
    idx, d, g, order = best
    n = len(s)
    lat = s.lattice
    A = np.linalg.norm(np.cross(lat.matrix[(idx+1) % 3], lat.matrix[(idx+2) % 3]))
    gmax = g.max()
    out['gap_max'] = gmax
    out['gap_sorted_max_over_d'] = gmax / d
    out['gap_2nd'] = np.sort(g)[-2] if n > 1 else 0
    out['gap_ratio_2nd'] = out['gap_2nd'] / (gmax + 1e-6)
    out['gap_max_other'] = max(out[f'maxgap_{k}'] for k in range(3) if k != idx)
    nL = int(np.sum(g > max(1.8, 0.6*gmax)))
    nL = max(nL, 1)
    out['n_layers'] = nL
    out['d_period'] = d
    out['area'] = A
    out['area_per_atom_layer'] = A * nL / n
    out['thickness'] = (d - np.sum(g[g > max(1.8, 0.6*gmax)])) / nL
    out['thick_over_gap'] = out['thickness'] / (gmax + 1e-6)
    out['vol_per_atom'] = s.volume / n
    out['density'] = s.density
    # surface atoms: atoms bounding the largest gap
    i = int(np.argmax(g)); a1 = order[i]; a2 = order[(i+1) % n]
    surf = [s[a1].specie, s[a2].specie]
    # true minimal cross-gap distance: distance between the two bounding atoms (with periodic images)
    dist_cross = s.get_distance(a1, a2)
    # min distance from atoms on lower surface to upper surface atoms in a window
    out['cross_gap_dist'] = dist_cross
    # Neighbor distances overall
    try:
        dm = s.distance_matrix + np.eye(n)*1e6
        nn = dm.min(1)
        out['nn_min'] = nn.min(); out['nn_mean'] = nn.mean(); out['nn_max'] = nn.max()
    except Exception:
        pass
    # covalent-radius based neighbor counts
    rc = np.array([_prop(sp, 'atomic_radius', 1.5) for sp in s.species])
    cns = []
    bond_lens_in, bond_lens_out = [], []
    nrm = np.cross(lat.matrix[(idx+1) % 3], lat.matrix[(idx+2) % 3]); nrm /= np.linalg.norm(nrm)
    for k, site in enumerate(s):
        nbrs = s.get_neighbors(site, 4.5)
        c = 0
        for nb in nbrs:
            cut = 1.25*(rc[k] + _prop(nb.specie, 'atomic_radius', 1.5))
            if nb.nn_distance < cut:
                c += 1
                v = nb.coords - site.coords
                comp_out = abs(v @ nrm) / (np.linalg.norm(v) + 1e-9)
                (bond_lens_out if comp_out > 0.5 else bond_lens_in).append(nb.nn_distance)
        cns.append(c)
    cns = np.array(cns)
    out['cn_mean'] = cns.mean(); out['cn_min'] = cns.min(); out['cn_max'] = cns.max(); out['cn_std'] = cns.std()
    out['frac_out_bonds'] = len(bond_lens_out) / (len(bond_lens_out) + len(bond_lens_in) + 1e-9)
    out['bond_in_mean'] = np.mean(bond_lens_in) if bond_lens_in else np.nan
    out['bond_out_mean'] = np.mean(bond_lens_out) if bond_lens_out else np.nan
    # surface species properties
    for nm, p in (('X', 'X'), ('Z', 'Z'), ('row', 'row'), ('group', 'group'), ('rad', 'atomic_radius'), ('mass', 'atomic_mass')):
        vals = [_prop(sp, p) for sp in surf]
        out[f'surf_{nm}_mean'] = np.nanmean(vals)
    # vdW radii sum ratio
    vdw = [_prop(sp, 'van_der_waals_radius', 2.0) for sp in surf]
    out['cross_over_vdw'] = dist_cross / (sum(vdw) + 1e-9)
    out['gap_over_vdw'] = gmax / (np.mean(vdw) + 1e-9)
    # per-atom count in surface layer region: atoms within 1A of surfaces
    fsorted = (s.frac_coords[:, idx] % 1.0) * d
    z1 = fsorted[a1]; z2 = fsorted[a2]
    def near(z):
        dz = np.abs(((fsorted - z) + d/2) % d - d/2); return np.sum(dz < 1.0)
    out['surf_atoms_per_area'] = (near(z1) + near(z2)) / (2*A)
    return out

def comp_feats(s):
    from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital, IonProperty
    global _EP, _ST, _VO
    try: _EP
    except NameError:
        _EP = ElementProperty.from_preset('magpie'); _ST = Stoichiometry(); _VO = ValenceOrbital()
    c = s.composition
    out = {}
    for fz in (_EP, _ST, _VO):
        try:
            for k, v in zip(fz.feature_labels(), fz.featurize(c)): out[k] = v
        except Exception:
            pass
    return out

def struct_feats(s):
    from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
    out = {}
    try:
        for k, v in zip(DensityFeatures().feature_labels(), DensityFeatures().featurize(s)): out[k] = v
    except Exception: pass
    try:
        g = GlobalSymmetryFeatures(desired_features=['spacegroup_num', 'crystal_system_int', 'is_centrosymmetric', 'n_symmetry_ops'])
        for k, v in zip(g.feature_labels(), g.featurize(s)): out[k] = float(v)
    except Exception: pass
    out['nsites'] = len(s)
    return out

def featurize_one(s):
    f = {}
    f.update(geom_feats(s)); f.update(comp_feats(s)); f.update(struct_feats(s))
    return f

_cache = None
def featurize(structs, save=True):
    global _cache
    if _cache is None:
        _cache = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
    rows, new = [], False
    for s in structs:
        k = skey(s)
        if k not in _cache:
            _cache[k] = featurize_one(s); new = True
        rows.append(_cache[k])
    if new and save:
        pickle.dump(_cache, open(CACHE, 'wb'))
    return pd.DataFrame(rows).astype(float)
