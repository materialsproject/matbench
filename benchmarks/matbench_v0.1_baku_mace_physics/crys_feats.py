"""Deterministic, label-free structure featurizer for matbench_phonons / matbench_dielectric (crys_*).
Vibrational physics: per-bond diatomic harmonic proxies (reduced mass, bond-valence strength, Badger/ionic force
constants) with extreme-value statistics; light-atom descriptors; bulk stiffness/packing; symmetry; Magpie composition.
Optical physics: Clausius-Mossotti / Lorentz-Lorenz from atomic polarizabilities, valence-electron density, Penn proxy.
Cache keyed by structure hash -> data/crys_<task>_feats.pkl"""
import numpy as np, pandas as pd, warnings, hashlib, os, pickle, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, '/home/ubuntu/baku_matbench/runs')
from pymatgen.core import Element
ROOT = '/home/ubuntu/baku_matbench'

_EL = {}
def eprop(sym):
    if sym in _EL: return _EL[sym]
    from matminer.utils.data import MagpieData
    global _MAG
    try: _MAG
    except NameError: _MAG = MagpieData(impute_nan=True)
    e = Element(sym)
    g = lambda p: float(_MAG.get_elemental_property(e, p))
    d = dict(m=float(e.atomic_mass), Z=e.Z, X=g('Electronegativity'), rcov=g('CovalentRadius') / 100.0,
             nval=g('NValence'), pol=g('Polarizability'), row=g('Row'), col=g('Column'),
             nsv=g('NsValence'), npv=g('NpValence'), ndv=g('NdValence'), nfv=g('NfValence'),
             gap=g('GSbandgap'), mv=g('MolarVolume'), mp=g('MeltingT'), ie=float(e.ionization_energy or 7.0))
    # ionic valence proxy: number of valence electrons for main group (s+p), s+d bounded for TM
    d['zv'] = min(d['nsv'] + d['npv'], 8 - (d['nsv'] + d['npv'])) if d['npv'] > 0 else d['nsv'] + min(d['ndv'], 2)
    d['zv'] = max(d['zv'], 1.0)
    _EL[sym] = d
    return d

def skey(s):
    return hashlib.md5((str(s.lattice.matrix.round(5).tolist()) + str([(sp.symbol, list(np.round(fc, 5))) for sp, fc in zip(s.species, s.frac_coords)])).encode()).hexdigest()

def stats(prefix, v, out, top=True):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        v = np.array([np.nan])
    sv = np.sort(v)[::-1]
    out[prefix + '_max'] = sv[0]
    out[prefix + '_mean'] = np.mean(v); out[prefix + '_min'] = sv[-1]; out[prefix + '_std'] = np.std(v)
    if top:
        out[prefix + '_top2'] = sv[min(1, len(sv) - 1)]; out[prefix + '_top3'] = sv[min(2, len(sv) - 1)]
        out[prefix + '_p95'] = np.percentile(v, 95); out[prefix + '_p90'] = np.percentile(v, 90)
        out[prefix + '_p75'] = np.percentile(v, 75); out[prefix + '_med'] = np.median(v)

LIGHT = ['H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F']

def struct_feats(s):
    out = {}
    n = len(s); syms = [sp.symbol for sp in s.species]
    P = [eprop(x) for x in syms]
    m = np.array([p['m'] for p in P]); rc = np.array([p['rcov'] for p in P]); X = np.array([p['X'] for p in P])
    zv = np.array([p['zv'] for p in P]); nv = np.array([p['nval'] for p in P]); pol = np.array([p['pol'] for p in P])
    V = s.volume
    out['n_sites'] = n; out['vpa'] = V / n; out['density'] = s.density
    out['m_mean'] = m.mean(); out['m_min'] = m.min(); out['m_max'] = m.max()
    out['inv_sqrt_mmin'] = 1 / np.sqrt(m.min()); out['inv_sqrt_mmean'] = 1 / np.sqrt(m.mean())
    out['m_harm'] = n / np.sum(1 / m)
    out['packing'] = np.sum(4 / 3 * np.pi * rc ** 3) / V
    out['debye_proxy'] = (V / n) ** (-1 / 3) / np.sqrt(m.mean())
    out['debye_proxy_harm'] = (V / n) ** (-1 / 3) / np.sqrt(out['m_harm'])
    a, b, c = s.lattice.abc; al, be, ga = s.lattice.angles
    out['lat_aniso'] = max(a, b, c) / min(a, b, c); out['ang_dev'] = np.std([al, be, ga])
    # neighbors
    nbrs = s.get_all_neighbors(r=4.0)
    rows = []
    cn_sites = np.zeros(n); dmin_site = np.full(n, np.nan)
    for i in range(n):
        nb = nbrs[i]
        if len(nb) == 0:
            nb = s.get_neighbors(s[i], 7.0)
        if len(nb) == 0: continue
        ds = np.array([x.nn_distance for x in nb]); dmin = ds.min(); dmin_site[i] = dmin
        for x, d in zip(nb, ds):
            j = x.index
            # bond criterion: covalent-radius sum tolerance OR within 1.2x nearest-neighbour shell
            if d < 1.2 * dmin or d < 1.15 * (rc[i] + rc[j]):
                rows.append((i, j, d)); cn_sites[i] += 1
    R = np.array(rows) if rows else np.zeros((0, 3))
    I = R[:, 0].astype(int); J = R[:, 1].astype(int); D = R[:, 2]
    mu = m[I] * m[J] / (m[I] + m[J])
    s_bv = np.exp((rc[I] + rc[J] - D) / 0.37)               # bond-valence-like strength
    dX = np.abs(X[I] - X[J])
    k_bv = s_bv / D ** 2                                     # strength per length^2
    k_d3 = 1 / D ** 3
    k_ion = zv[I] * zv[J] / D ** 3
    d0 = 0.6 * (rc[I] + rc[J]); k_bad = 1 / np.clip(D - d0, 0.2, None) ** 3  # Badger-like
    k_d5 = 1 / D ** 5
    K = dict(bv=k_bv, d3=k_d3, ion=k_ion, bad=k_bad, d5=k_d5)
    om = {kk: np.sqrt(v / mu) for kk, v in K.items()}
    for kk, v in om.items():
        stats('w_' + kk, v, out)
    stats('mu', mu, out, top=False); stats('d', D, out, top=False); stats('sbv', s_bv, out, top=False)
    stats('dmis', D - (rc[I] + rc[J]), out, top=False)
    out['inv_sqrt_mumin'] = 1 / np.sqrt(mu.min()) if len(mu) else np.nan
    # lightest-atom bonds
    lightest = m.min(); L = m[I] <= lightest + 1e-6
    for kk in ['bv', 'ion', 'd3']:
        stats('wL_' + kk, om[kk][L], out, top=False)
    out['d_min_light'] = D[L].min() if L.any() else np.nan
    out['cn_light'] = cn_sites[m <= lightest + 1e-6].mean()
    out['frac_light'] = np.mean(m <= lightest + 1e-6)
    for el in ['H', 'O', 'N', 'C', 'B', 'F', 'Li', 'Si', 'S']:
        msk = np.array([syms[i] == el for i in I]) if len(I) else np.zeros(0, bool)
        out['dmin_' + el] = D[msk].min() if msk.any() else 0.0
        out['wmax_' + el] = om['bv'][msk].max() if msk.any() else 0.0
        out['frac_' + el] = syms.count(el) / n
    out['frac_lightset'] = np.mean([x in LIGHT for x in syms])
    # heteropolar bonds: max dX, strongest bond partner
    stats('dX', dX, out, top=False)
    out['cn_mean'] = cn_sites.mean(); out['cn_min'] = cn_sites.min(); out['cn_max'] = cn_sites.max()
    out['dmin'] = np.nanmin(dmin_site)
    out['n_bonds_per_atom'] = len(D) / n
    # sum-of-springs per atom (Einstein-like)
    ks = np.zeros(n)
    np.add.at(ks, I, k_bv)
    stats('ein', np.sqrt(ks / m), out)
    ks2 = np.zeros(n); np.add.at(ks2, I, k_ion); stats('einion', np.sqrt(ks2 / m), out)
    # optical physics
    out['pol_sum_per_V'] = pol.sum() / V
    phi = 4 * np.pi / 3 * pol.sum() / V
    out['cm_phi'] = phi
    out['n_cm'] = np.sqrt((1 + 2 * min(phi, 0.95)) / (1 - min(phi, 0.95)))
    ne = nv.sum() / V; out['ne'] = ne; out['wp'] = np.sqrt(ne)
    # symmetry
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sga = SpacegroupAnalyzer(s, symprec=0.1)
        sg = sga.get_space_group_number(); out['sg'] = sg
        out['csys'] = ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic'].index(sga.get_crystal_system())
        out['n_wyck'] = len(set(sga.get_symmetry_dataset().wyckoffs))
    except Exception:
        out['sg'] = -1; out['csys'] = -1; out['n_wyck'] = -1
    return out

def comp_feats(s):
    import fx_feats
    nm, v = fx_feats.featurize_one(s.composition.reduced_formula)
    return dict(zip(['c|' + x for x in nm], v))

def featurize_one(s):
    d = struct_feats(s); d.update(comp_feats(s)); return d

def get(task, structures, n_jobs=2):
    cache = f'{ROOT}/data/crys_{task}_feats.pkl'
    C = pickle.load(open(cache, 'rb')) if os.path.exists(cache) else {}
    keys = [skey(s) for s in structures]
    todo = [(k, s) for k, s in zip(keys, structures) if k not in C]
    if todo:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs, batch_size=20, verbose=2)(delayed(featurize_one)(s) for _, s in todo)
        for (k, _), r in zip(todo, res): C[k] = r
        pickle.dump(C, open(cache, 'wb'))
    df = pd.DataFrame([C[k] for k in keys])
    import glob
    M = {}
    for fn in sorted(glob.glob(f'{ROOT}/data/crys_{task}_mlip_*of*.pkl')): M.update(pickle.load(open(fn, 'rb')))
    if M:
        mf = pd.DataFrame([M.get(k, {}) for k in keys])
        df = pd.concat([df, mf], axis=1)
    md = f'{ROOT}/data/crys_{task}_macedesc.pkl'
    if os.environ.get('CRYS_MD', '1') == '1' and os.path.exists(md):
        D = pickle.load(open(md, 'rb'))
        if all(k in D for k in keys):
            X = np.vstack([D[k] for k in keys]); df = pd.concat([df, pd.DataFrame(X, columns=[f'md{i}' for i in range(X.shape[1])])], axis=1)
    return df

if __name__ == '__main__':
    task = sys.argv[1]
    df = pd.read_pickle(f'{ROOT}/data/crys/{task}.pkl')
    import time; t = time.time()
    print(featurize_one(df.structure.iloc[0]).__len__(), time.time() - t)
    F = get(task, list(df.structure))
    print(F.shape)
