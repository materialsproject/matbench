"""Deterministic composition featurizer (label-free). Cache: data/fx_feat_cache.pkl  {formula: np.float32 vector}."""
import os, pickle, signal, warnings, math
import numpy as np
warnings.filterwarnings("ignore")
ROOT = "/home/ubuntu/baku_matbench"
CACHE = f"{ROOT}/data/fx_feat_cache.pkl"
ANIONS = ["F","O","Cl","N","Br","S","I","Se","C","Te","P","As","H","Sb","Si","B","Ge"]  # rough anion priority by EN
NEG = {"F":-1,"Cl":-1,"Br":-1,"I":-1,"O":-2,"S":-2,"Se":-2,"Te":-2,"N":-3,"P":-3,"As":-3,"Sb":-3,"C":-4,"Si":-4,"Ge":-4,"B":-3,"H":-1}
_F = None

def _mm():
    global _F
    if _F is None:
        from matminer.featurizers.composition import (ElementProperty, Stoichiometry, ValenceOrbital, IonProperty,
            BandCenter, Meredig, ElementFraction, TMetalFraction, AtomicOrbitals, YangSolidSolution, Miedema, WenAlloys)
        ep = ElementProperty.from_preset("magpie", impute_nan=True)
        ep2 = ElementProperty("magpie", ["AllenElectronegativity","Polarizability","FirstIonizationEnergy","ElectronAffinity",
              "MolarVolume","BoilingT","HeatVaporization","BulkModulus","ZungerPP-r_sigma","ZungerPP-r_pi","phi","n_ws^third","MiracleRadius","Density","HeatFusion"],
              ["minimum","maximum","range","mean","avg_dev"], impute_nan=True)
        ep3 = ElementProperty.from_preset("matminer", impute_nan=True)
        _F = [("mag",ep),("mag2",ep2),("pmg",ep3),("sto",Stoichiometry()),("vo",ValenceOrbital()),("ion",IonProperty(fast=True,impute_nan=True)),
              ("bc",BandCenter(impute_nan=True)),("mer",Meredig(impute_nan=True)),("tm",TMetalFraction()),
              ("ao",AtomicOrbitals()),("yang",YangSolidSolution(impute_nan=True)),("mie",Miedema(impute_nan=True)),("ef",ElementFraction())]
    return _F

class _TO(Exception): pass
def _alarm(*a): raise _TO()

def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else np.nan
    except Exception:
        return np.nan

def _dcount(el, ox):
    """d electrons remaining on a d-block cation of formal charge ox."""
    if not el.is_transition_metal: return np.nan
    g = el.group
    return float(min(10, max(0, g - ox)))

def physics(comp):
    from pymatgen.core import Element
    out = {}
    fr = comp.fractional_composition.get_el_amt_dict()
    els = {s: Element(s) for s in fr}
    n = len(fr)
    X = {s: (_num(e.X) if _num(e.X)==_num(e.X) else 1.5) for s, e in els.items()}
    # --- anion/cation partition ---
    an = [s for s in fr if s in NEG]
    an = sorted(an, key=lambda s: -X[s])
    # anions: non-metal elements more electronegative than mean, at least the most EN if in NEG
    meanX = sum(fr[s]*X[s] for s in fr)
    anions = [s for s in an if X[s] > meanX] if n > 1 else []
    cations = [s for s in fr if s not in anions]
    fa = sum(fr[s] for s in anions); fc = 1 - fa
    out["f_anion"] = fa; out["n_anion"] = len(anions); out["n_cation"] = len(cations); out["n_el"] = n
    qneg = -sum(fr[s]*NEG[s] for s in anions)
    out["qneg"] = qneg
    def ox_lists(s):
        e = els[s]
        com = [o for o in e.common_oxidation_states if o > 0]; al = [o for o in e.oxidation_states if o > 0]
        ic = [o for o in getattr(e, "icsd_oxidation_states", ()) if o > 0]
        return com, (ic or al or com), al
    qc_min = qc_max = qi_min = qi_max = qa_max = qval = 0.0
    for s in cations:
        com, ic, al = ox_lists(s)
        e = els[s]
        nv = 0
        try:
            g = e.group
            nv = g if g <= 12 else g - 10
            if e.is_lanthanoid or e.is_actinoid: nv = 3
        except Exception: pass
        qval += fr[s]*nv
        qc_min += fr[s]*(min(com) if com else 0); qc_max += fr[s]*(max(com) if com else 0)
        qi_min += fr[s]*(min(ic) if ic else 0); qi_max += fr[s]*(max(ic) if ic else 0)
        qa_max += fr[s]*(max(al) if al else 0)
    out.update(qc_min=qc_min, qc_max=qc_max, qi_min=qi_min, qi_max=qi_max, qval=qval)
    out["bal_common"] = float(qc_min - 1e-6 <= qneg <= qc_max + 1e-6 and qneg > 0)
    out["bal_icsd"] = float(qi_min - 1e-6 <= qneg <= qi_max + 1e-6 and qneg > 0)
    out["bal_all"] = float(qneg <= qa_max + 1e-6 and qneg > 0)
    out["excess_val"] = qval - qneg            # leftover valence electrons per atom if all anions closed-shell
    out["excess_cmax"] = qc_max - qneg; out["deficit_cmin"] = qc_min - qneg
    out["excess_imax"] = qi_max - qneg; out["deficit_imin"] = qi_min - qneg
    out["gap_to_bal"] = max(0.0, qc_min - qneg, qneg - qc_max)
    out["avg_cat_ox_needed"] = qneg/fc if fc > 0 else 0.0
    # total valence e parity-ish
    tot_val = 0.0
    for s in fr:
        e = els[s]; g = e.group
        v = g if g <= 12 else g - 10
        if e.is_lanthanoid or e.is_actinoid: v = 3
        tot_val += fr[s]*v
    out["vec"] = tot_val
    out["vec_per_anion"] = tot_val/fa if fa > 0 else -1
    # --- cation / anion property contrast ---
    def wstat(keys, fn, pre):
        vals = [(fn(s), fr[s]) for s in keys]; vals = [(v, w) for v, w in vals if v == v]
        if not vals:
            out[pre+"_mean"] = out[pre+"_min"] = out[pre+"_max"] = np.nan; return
        ws = sum(w for _, w in vals)
        out[pre+"_mean"] = sum(v*w for v, w in vals)/ws
        out[pre+"_min"] = min(v for v, _ in vals); out[pre+"_max"] = max(v for v, _ in vals)
    ie1 = lambda s: _num(els[s].ionization_energies[0]) if els[s].ionization_energies else np.nan
    ea = lambda s: _num(els[s].electron_affinity)
    pol = lambda s: _num(MAG("Polarizability", s)); vol = lambda s: _num(MAG("MolarVolume", s))
    allen = lambda s: _num(MAG("AllenElectronegativity", s))
    for nm, keys in (("cat", cations), ("an", anions)):
        wstat(keys, lambda s: X[s], nm+"_X"); wstat(keys, ie1, nm+"_IE"); wstat(keys, ea, nm+"_EA")
        wstat(keys, allen, nm+"_allen"); wstat(keys, lambda s: _num(els[s].atomic_radius), nm+"_r")
        wstat(keys, lambda s: _num(MAG("CovalentRadius", s)), nm+"_rcov")
        wstat(keys, lambda s: float(els[s].row), nm+"_row")
    out["dX_mean"] = out["an_X_mean"] - out["cat_X_mean"]; out["dX_min"] = out["an_X_min"] - out["cat_X_max"]
    out["dX_max"] = out["an_X_max"] - out["cat_X_min"]
    out["dAllen_mean"] = out["an_allen_mean"] - out["cat_allen_mean"]; out["dAllen_min"] = out["an_allen_min"] - out["cat_allen_max"]
    out["homo_lumo_proxy"] = out["an_IE_mean"] - out["cat_EA_mean"]
    out["homo_lumo_proxy2"] = out["an_IE_min"] - out["cat_EA_max"]
    out["ct_gap_proxy"] = out["cat_IE_min"] - out["an_EA_max"]
    out["r_ratio"] = out["cat_r_mean"]/out["an_r_mean"] if out["an_r_mean"] == out["an_r_mean"] and out["an_r_mean"] else np.nan
    # Herzfeld: R/V  with R = 4/3 pi N_A alpha
    hz = [(2.5227*pol(s)/vol(s), fr[s]) for s in fr if pol(s) == pol(s) and vol(s) == vol(s) and vol(s) > 0]
    if hz:
        out["herz_mean"] = sum(v*w for v, w in hz)/sum(w for _, w in hz); out["herz_max"] = max(v for v, _ in hz); out["herz_min"] = min(v for v, _ in hz)
        sp = sum(fr[s]*pol(s) for s in fr if pol(s) == pol(s)); sv = sum(fr[s]*vol(s) for s in fr if vol(s) == vol(s))
        out["herz_mix"] = 2.5227*sp/sv if sv else np.nan
    else:
        out["herz_mean"] = out["herz_max"] = out["herz_min"] = out["herz_mix"] = np.nan
    # metallic / covalent radius
    mr = [(_num(els[s].metallic_radius)/_num(MAG("CovalentRadius", s))*100, fr[s]) for s in fr if _num(els[s].metallic_radius) == _num(els[s].metallic_radius)]
    out["rmet_rcov"] = sum(v*w for v, w in mr)/sum(w for _, w in mr) if mr else np.nan
    # --- d / f filling assuming cation average oxidation to balance (uniform scaling between min & max common) ---
    t = 0.5
    if qc_max > qc_min: t = min(1.0, max(0.0, (qneg - qc_min)/(qc_max - qc_min)))
    dvals = []; fpart = 0.0; d0 = d10 = dpart = 0.0
    for s in cations:
        e = els[s]; com, ic, al = ox_lists(s)
        ox = (min(com) + t*(max(com) - min(com))) if com else 0.0
        if anions == []: ox = 0.0
        dc = _dcount(e, ox)
        if dc == dc:
            dvals.append((dc, fr[s]))
            if dc < 0.25: d0 += fr[s]
            elif dc > 9.75: d10 += fr[s]
            else: dpart += fr[s]
        if e.is_lanthanoid or e.is_actinoid:
            if s not in ("La","Lu","Y","Gd","Th"): fpart += fr[s]
    out["d0_frac"] = d0; out["d10_frac"] = d10; out["dpart_frac"] = dpart; out["fpart_frac"] = fpart
    out["d_fill_mean"] = (sum(v*w for v, w in dvals)/sum(w for _, w in dvals)/10.0) if dvals else -1.0
    out["d_fill_openness"] = (sum(min(v, 10-v)*w for v, w in dvals)/sum(w for _, w in dvals)) if dvals else -1.0
    # --- chemistry flags ---
    S = set(fr)
    grp = lambda L: sum(fr.get(s, 0) for s in L)
    out["x_O"] = grp(["O"]); out["x_hal"] = grp(["F","Cl","Br","I"]); out["x_chal"] = grp(["S","Se","Te"])
    out["x_pn"] = grp(["N","P","As","Sb","Bi"]); out["x_C"] = grp(["C"]); out["x_N"] = grp(["N"]); out["x_H"] = grp(["H"])
    out["x_B"] = grp(["B"]); out["x_tet"] = grp(["Si","Ge","Sn","Pb"]); out["x_F"] = grp(["F"])
    met = sum(w for s, w in fr.items() if els[s].is_metal)
    out["x_metal"] = met; out["intermetallic"] = float(met > 0.999)
    out["x_alk"] = sum(w for s, w in fr.items() if els[s].is_alkali or els[s].is_alkaline)
    out["x_tm"] = sum(w for s, w in fr.items() if els[s].is_transition_metal)
    out["x_re"] = sum(w for s, w in fr.items() if els[s].is_lanthanoid or els[s].is_actinoid)
    out["x_post"] = sum(w for s, w in fr.items() if els[s].is_post_transition_metal)
    out["x_metalloid"] = sum(w for s, w in fr.items() if els[s].is_metalloid)
    out["x_3d"] = sum(w for s, w in fr.items() if els[s].is_transition_metal and els[s].row == 4)
    out["x_45d"] = sum(w for s, w in fr.items() if els[s].is_transition_metal and els[s].row > 4)
    w = np.array(list(fr.values()))
    out["entropy"] = float(-(w*np.log(w)).sum()); out["max_frac"] = float(w.max()); out["min_frac"] = float(w.min())
    # stoichiometric complexity
    amt = np.array(list(comp.get_el_amt_dict().values()), float)
    out["natoms_formula"] = float(amt.sum()); out["frac_nonint"] = float(np.mean(np.abs(amt - np.round(amt)) > 1e-6))
    red = comp.reduced_composition
    out["natoms_reduced"] = float(red.num_atoms)
    ramt = np.array(list(red.get_el_amt_dict().values()), float)
    out["red_max_amt"] = float(ramt.max()); out["red_min_amt"] = float(ramt.min())
    out["dopant_like"] = float(w.min() < 0.02)
    # --- pymatgen oxidation state solver (timeout-safe) ---
    g = None
    try:
        signal.signal(signal.SIGALRM, _alarm); signal.setitimer(signal.ITIMER_REAL, 3.0)
        c2 = comp
        if out["frac_nonint"] > 0:
            for m in (2, 3, 4, 5, 8, 10, 20, 100):
                a2 = amt*m
                if np.all(np.abs(a2 - np.round(a2)) < 1e-6):
                    from pymatgen.core import Composition
                    c2 = Composition({k: round(v*m) for k, v in comp.get_el_amt_dict().items()}); break
        if c2.num_atoms <= 400:
            g = c2.oxi_state_guesses(max_sites=-1)
    except BaseException as ex:
        if isinstance(ex, KeyboardInterrupt): raise
        g = None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    out["oxi_ok"] = float(bool(g)); out["oxi_n"] = float(min(len(g), 20)) if g else 0.0
    if g:
        g0 = g[0]
        ox = np.array([g0[s] for s in fr]); ww = np.array([fr[s] for s in fr])
        out["oxi_max"] = ox.max(); out["oxi_min"] = ox.min(); out["oxi_absmean"] = float((np.abs(ox)*ww).sum())
        out["oxi_nonint"] = float(np.mean(np.abs(ox - np.round(ox)) > 1e-6))
        dv = [(_dcount(els[s], g0[s]), fr[s]) for s in fr if g0[s] > 0]; dv = [(a, b) for a, b in dv if a == a]
        out["oxi_d_open"] = (sum(min(a, 10-a)*b for a, b in dv)/sum(b for _, b in dv)) if dv else -1.0
        out["oxi_d0"] = sum(b for a, b in dv if a < 0.25); out["oxi_d10"] = sum(b for a, b in dv if a > 9.75)
        out["oxi_dpart"] = sum(b for a, b in dv if 0.25 <= a <= 9.75)
        cat = [s for s in fr if g0[s] > 0]; ani = [s for s in fr if g0[s] < 0]
        # ionisation energy at formal oxidation state (next IE = cost to oxidise further ~ conduction/valence proxy)
        def ie_at(s, k):
            L = els[s].ionization_energies; k = int(round(k))
            return _num(L[k]) if 0 <= k < len(L) else np.nan
        nxt = [ie_at(s, g0[s]) for s in cat]; cur = [ie_at(s, g0[s]-1) for s in cat]
        nxt = [v for v in nxt if v == v]; cur = [v for v in cur if v == v]
        out["oxi_IEnext_min"] = min(nxt) if nxt else np.nan; out["oxi_IEcur_max"] = max(cur) if cur else np.nan
        out["oxi_IEcur_min"] = min(cur) if cur else np.nan
        out["oxi_dX"] = (min(X[s] for s in ani) - max(X[s] for s in cat)) if cat and ani else np.nan
        common = all((round(g0[s]) in els[s].common_oxidation_states) and abs(g0[s]-round(g0[s])) < 1e-6 for s in fr)
        out["oxi_all_common"] = float(common)
    else:
        for k in ("oxi_max","oxi_min","oxi_absmean","oxi_nonint","oxi_d_open","oxi_d0","oxi_d10","oxi_dpart","oxi_IEnext_min","oxi_IEcur_max","oxi_IEcur_min","oxi_dX","oxi_all_common"):
            out[k] = np.nan
    return out

_MAG = None
def MAG(prop, s):
    global _MAG
    if _MAG is None:
        from matminer.utils.data import MagpieData
        _MAG = MagpieData(impute_nan=False)
    try:
        from pymatgen.core import Element
        return _MAG.get_elemental_property(Element(s), prop)
    except Exception:
        return np.nan

def featurize_one(formula):
    from pymatgen.core import Composition
    comp = Composition(formula)
    vals = []; names = []
    for pre, f in _mm():
        try:
            v = f.featurize(comp)
        except Exception:
            v = [np.nan]*len(f.feature_labels())
        for l, x in zip(f.feature_labels(), v):
            names.append(f"{pre}|{l}"); vals.append(_num(x) if not isinstance(x, str) else np.nan)
    p = physics(comp)
    for k, v in p.items():
        names.append("phy|"+k); vals.append(_num(v))
    return names, np.array(vals, dtype=np.float32)

_C = None
def load_cache():
    global _C
    if _C is None:
        _C = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {"names": None, "X": {}}
    return _C

def get_features(formulas):
    """-> (names, X float32 [n, d]).  Uses cache, computes missing on the fly."""
    c = load_cache()
    rows = []
    for f in formulas:
        if f not in c["X"]:
            nm, v = featurize_one(f); c["names"] = nm; c["X"][f] = v
        rows.append(c["X"][f])
    return c["names"], np.vstack(rows)

if __name__ == "__main__":
    import pandas as pd, sys, time
    from joblib import Parallel, delayed
    fs = []
    for t in ["matbench_expt_gap","matbench_expt_is_metal","matbench_glass"]:
        fs += pd.read_pickle(f"{ROOT}/data/{t}.pkl").iloc[:, 0].tolist()
    fs = sorted(set(fs)); print(len(fs), "unique formulas", flush=True)
    t0 = time.time()
    nm, v = featurize_one(fs[0]); print(len(nm), "features; 1 took", time.time()-t0, flush=True)
    res = Parallel(n_jobs=3, batch_size=50, verbose=5)(delayed(featurize_one)(f) for f in fs)
    cache = {"names": res[0][0], "X": {f: r[1] for f, r in zip(fs, res)}}
    assert all(len(r[1]) == len(nm) for r in res)
    pickle.dump(cache, open(CACHE, "wb")); print("saved", len(fs), time.time()-t0)
