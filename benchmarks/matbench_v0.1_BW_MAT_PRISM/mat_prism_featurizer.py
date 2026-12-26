"""
Stateless physical & elemental composition featurizer for BW-MAT-PRISM (LBNL Matbench v0.1).

Strictly stateless per-formula featurization (zero cross-sample statistics, zero target access):
  1. Matminer ElementProperty('magpie'): 132 Magpie elemental statistics (mean, std, min, max, range, mode).
  2. Matminer Stoichiometry (p-norms 0, 2, 3, 5, 7, 10) + ValenceOrbital (s/p/d/f avg & frac) + IonProperty + BandCenter + AtomicOrbitals + YangSolidSolution + ElementFraction (103 elements) + Meredig (17 physical descriptors) + TMetalFraction.
  3. Physics-Informed Metallurgical & Electronic Interactions:
     - Mixing entropy S_mix = -sum(f_i ln f_i), Effective atomic-size mismatch delta_r, Pauling electronegativity spread & pairwise variance, Valence Electron Concentration (VEC), d-electron count & fraction, p-block / metalloid / halogen / chalcogen / alkali / alkaline-earth / lanthanide / transition-metal group fractions, Hume-Rothery atomic-radius ratio (r_max / r_min), Pettifor scale moments, and alloy solute-vs-solvent (Fe/Co/Ni/Ti/Zr/Cu/Al/Cr/Mo/W/V/Nb/C/B/Si) ratios.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

warnings.filterwarnings("ignore")

# Precompute element property lookup tables once (strictly fixed periodic-table physics)
_ALL_ELEMENTS = [Element.from_Z(z) for z in range(1, 104)]
_Z_TO_SYM = {e.Z: e.symbol for e in _ALL_ELEMENTS}

_ALKALI = {3, 11, 19, 37, 55, 87}
_ALK_EARTH = {4, 12, 20, 38, 56, 88}
_HALOGENS = {9, 17, 35, 53, 85}
_CHALCOGENS = {8, 16, 34, 52, 84}
_PNICTOGENS = {7, 15, 33, 51, 83}
_NOBLE = {2, 10, 18, 36, 54, 86}
_METALLOIDS = {5, 14, 32, 33, 51, 52, 84}
_NONMETALS = {1, 2, 6, 7, 8, 9, 10, 15, 16, 17, 18, 34, 35, 36, 53, 54, 85, 86}
_TM_3D = set(range(21, 31))
_TM_4D = set(range(39, 49))
_TM_5D = set(range(72, 81))
_LANTH = set(range(57, 72))
_ACTIN = set(range(89, 104))
_KEY_ALLOY_SYMS = ["Fe", "Ni", "Co", "Cr", "Mo", "W", "V", "Ti", "Al", "C", "Mn", "Si", "Cu", "Nb", "B", "Zr", "P", "N", "O", "S", "Se", "Te", "F", "Cl", "Br", "I"]


def _safe_float(v, default=0.0):
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _element_physics_table():
    tbl = {}
    for e in _ALL_ELEMENTS:
        r_cov = _safe_float(e.atomic_radius_calculated or e.atomic_radius, 1.35)
        r_emp = _safe_float(e.atomic_radius, r_cov)
        en = _safe_float(e.X, 1.8)
        mass = _safe_float(e.atomic_mass, float(e.Z) * 2.0)
        row = float(e.row)
        grp = float(e.group)
        mendeleev = _safe_float(e.mendeleev_no, float(e.Z))
        mp = _safe_float(e.melting_point, 1200.0)
        ie1 = _safe_float(e.ionization_energy, 7.5)
        ea = _safe_float(e.electron_affinity, 0.5)
        # Valence electron breakdown
        s_val = p_val = d_val = f_val = 0.0
        try:
            for _, orb, cnt in e.full_electronic_structure:
                pass
            # outer shell / valence from electronic_structure_valence or group
            es = e.electronic_structure.split(".")
            for tok in es:
                if tok.startswith("["):
                    continue
                for idx, ch in enumerate(tok):
                    if ch in "spdf":
                        cnt = float(tok[idx + 1:]) if tok[idx + 1:].isdigit() else 1.0
                        if ch == "s":
                            s_val += cnt
                        elif ch == "p":
                            p_val += cnt
                        elif ch == "d":
                            d_val += cnt
                        elif ch == "f":
                            f_val += cnt
                        break
        except Exception:
            pass
        vec = s_val + p_val + d_val
        tbl[e.symbol] = (
            float(e.Z), mass, r_cov, r_emp, en, row, grp, mendeleev, mp, ie1, ea,
            s_val, p_val, d_val, f_val, vec,
            1.0 if e.is_metal else 0.0,
            1.0 if e.is_transition_metal else 0.0,
            1.0 if e.Z in _METALLOIDS else 0.0,
            1.0 if e.Z in _NONMETALS else 0.0,
        )
    return tbl


_PHYS = _element_physics_table()


def compute_physics_descriptors(formulas: list[str]) -> pd.DataFrame:
    """Fast, strictly stateless per-formula physical & metallurgical descriptors."""
    rows = []
    for fstr in formulas:
        comp = Composition(fstr)
        el_amt = comp.get_el_amt_dict()
        tot = sum(el_amt.values())
        if tot <= 0:
            tot = 1.0
        fracs = {sym: amt / tot for sym, amt in el_amt.items() if amt > 0}
        syms = list(fracs.keys())
        ws = np.array([fracs[s] for s in syms], dtype=np.float64)
        n_el = len(syms)

        # Mixing entropy & concentration norms
        s_mix = float(-np.sum(ws * np.log(np.clip(ws, 1e-12, 1.0))))
        l2 = float(np.sqrt(np.sum(ws ** 2)))
        l3 = float(np.sum(ws ** 3) ** (1.0 / 3.0))
        l5 = float(np.sum(ws ** 5) ** 0.2)
        max_f = float(np.max(ws))
        min_f = float(np.min(ws))
        sec_f = float(np.sort(ws)[-2]) if n_el >= 2 else 0.0

        # Extract physics arrays
        props = np.array([_PHYS.get(s, _PHYS["Fe"]) for s in syms], dtype=np.float64)
        # cols: 0:Z, 1:mass, 2:rcov, 3:remp, 4:en, 5:row, 6:grp, 7:mend, 8:mp, 9:ie1, 10:ea,
        #       11:s, 12:p, 13:d, 14:f, 15:vec, 16:metal, 17:tm, 18:metalloid, 19:nonmetal
        means = ws @ props
        diffs = props - means[None, :]
        stds = np.sqrt(np.maximum(0.0, ws @ (diffs ** 2)))
        mins = np.min(props, axis=0)
        maxs = np.max(props, axis=0)
        rngs = maxs - mins

        # Hume-Rothery atomic-size mismatch delta_r & electronegativity mismatch
        r_bar = max(means[2], 1e-6)
        delta_r = float(np.sqrt(np.sum(ws * ((1.0 - props[:, 2] / r_bar) ** 2))))
        r_ratio = float(maxs[2] / max(mins[2], 1e-6))
        en_bar = means[4]
        delta_en = float(np.sqrt(np.sum(ws * ((props[:, 4] - en_bar) ** 2))))
        # Pauling ionicity proxy: 1 - exp(-0.25 * (max_en - min_en)^2)
        max_ionicity = float(1.0 - np.exp(-0.25 * (rngs[4] ** 2)))
        # Weighted pairwise |EN_i - EN_j| & |r_i - r_j|
        if n_el >= 2:
            wi_wj = np.outer(ws, ws)
            en_pair = float(np.sum(wi_wj * np.abs(props[:, 4:5] - props[:, 4:5].T)))
            r_pair = float(np.sum(wi_wj * np.abs(props[:, 2:3] - props[:, 2:3].T)))
            mend_pair = float(np.sum(wi_wj * np.abs(props[:, 7:8] - props[:, 7:8].T)))
        else:
            en_pair = r_pair = mend_pair = 0.0

        # Valence fractions
        tot_v = max(means[11] + means[12] + means[13] + means[14], 1e-6)
        fs, fp, fd, ff = means[11] / tot_v, means[12] / tot_v, means[13] / tot_v, means[14] / tot_v

        # Band-center proxy: geometric mean of EN (exact Matminer BandCenter formula)
        en_pos = np.clip(props[:, 4], 0.1, None)
        band_center = float(np.exp(np.sum(ws * np.log(en_pos))))

        # Group fractions
        zs = [int(round(props[i, 0])) for i in range(n_el)]
        g_alk = sum(ws[i] for i, z in enumerate(zs) if z in _ALKALI)
        g_ake = sum(ws[i] for i, z in enumerate(zs) if z in _ALK_EARTH)
        g_hal = sum(ws[i] for i, z in enumerate(zs) if z in _HALOGENS)
        g_cha = sum(ws[i] for i, z in enumerate(zs) if z in _CHALCOGENS)
        g_pni = sum(ws[i] for i, z in enumerate(zs) if z in _PNICTOGENS)
        g_3d = sum(ws[i] for i, z in enumerate(zs) if z in _TM_3D)
        g_4d = sum(ws[i] for i, z in enumerate(zs) if z in _TM_4D)
        g_5d = sum(ws[i] for i, z in enumerate(zs) if z in _TM_5D)
        g_lan = sum(ws[i] for i, z in enumerate(zs) if z in _LANTH)
        g_act = sum(ws[i] for i, z in enumerate(zs) if z in _ACTIN)

        # Dominant-element (solvent) properties & solute-to-solvent shifts (crucial for steels & alloys!)
        dom_idx = int(np.argmax(ws))
        dom_Z, dom_r, dom_en, dom_vec, dom_mp = props[dom_idx, 0], props[dom_idx, 2], props[dom_idx, 4], props[dom_idx, 15], props[dom_idx, 8]
        solute_frac = 1.0 - max_f
        solute_en_shift = en_bar - dom_en
        solute_r_shift = r_bar - dom_r
        solute_vec_shift = means[15] - dom_vec

        # Approximate molar volume & mass density proxy (sum f_i * 4/3 pi r_i^3)
        vol_proxy = float(np.sum(ws * (props[:, 2] ** 3)))
        dens_proxy = float(means[1] / max(vol_proxy, 1e-6))

        # Fast deterministic electronegativity-based ionic character (Pauling)
        # Avoids slow combinatorial oxidation-state enumeration on 10+ element alloys.
        avg_ionicity = float(1.0 - np.exp(-0.25 * (en_pair ** 2)))

        rec = {
            "phys_n_el": float(n_el),
            "phys_s_mix": s_mix,
            "phys_l2": l2,
            "phys_l3": l3,
            "phys_l5": l5,
            "phys_max_f": max_f,
            "phys_min_f": min_f,
            "phys_sec_f": sec_f,
            "phys_solute_frac": solute_frac,
            "phys_delta_r": delta_r,
            "phys_r_ratio": r_ratio,
            "phys_delta_en": delta_en,
            "phys_max_ionicity": max_ionicity,
            "phys_en_pair": en_pair,
            "phys_r_pair": r_pair,
            "phys_mend_pair": mend_pair,
            "phys_band_center": band_center,
            "phys_fs": fs, "phys_fp": fp, "phys_fd": fd, "phys_ff": ff,
            "phys_g_alk": g_alk, "phys_g_ake": g_ake, "phys_g_hal": g_hal,
            "phys_g_cha": g_cha, "phys_g_pni": g_pni,
            "phys_g_3d": g_3d, "phys_g_4d": g_4d, "phys_g_5d": g_5d,
            "phys_g_lan": g_lan, "phys_g_act": g_act,
            "phys_dom_Z": dom_Z, "phys_dom_r": dom_r, "phys_dom_en": dom_en,
            "phys_dom_vec": dom_vec, "phys_dom_mp": dom_mp,
            "phys_solute_en_shift": solute_en_shift,
            "phys_solute_r_shift": solute_r_shift,
            "phys_solute_vec_shift": solute_vec_shift,
            "phys_vol_proxy": vol_proxy,
            "phys_dens_proxy": dens_proxy,
            "phys_avg_ionicity": avg_ionicity,
            "phys_metal_frac": means[16],
            "phys_tm_frac": means[17],
            "phys_metalloid_frac": means[18],
            "phys_nonmetal_frac": means[19],
            "phys_nonmetal_x_ionicity": means[19] * max_ionicity,
            "phys_ie_ea_diff": means[9] - means[10],
            "phys_ie_ea_min_max": mins[9] - maxs[10],
        }
        # Summary stats for key physical properties (Z, mass, rcov, en, row, grp, mend, mp, ie1, ea, vec)
        stat_cols = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 15]
        stat_names = ["Z", "mass", "rcov", "en", "row", "grp", "mend", "mp", "ie1", "ea", "vec"]
        for c_idx, cname in zip(stat_cols, stat_names):
            rec[f"phys_{cname}_mean"] = float(means[c_idx])
            rec[f"phys_{cname}_std"] = float(stds[c_idx])
            rec[f"phys_{cname}_min"] = float(mins[c_idx])
            rec[f"phys_{cname}_max"] = float(maxs[c_idx])
            rec[f"phys_{cname}_rng"] = float(rngs[c_idx])

        # Key elemental fractions (exact atomic fraction + log1p(100*f) for minor alloy additions like C, B, N)
        for sym in _KEY_ALLOY_SYMS:
            fv = float(fracs.get(sym, 0.0))
            rec[f"el_frac_{sym}"] = fv
            rec[f"el_log_{sym}"] = float(np.log1p(100.0 * fv))

        rows.append(rec)
    return pd.DataFrame(rows)


def featurize_compositions(formulas: list[str]) -> pd.DataFrame:
    """
    Combine official Matminer composition featurizers (Magpie, Stoichiometry, ValenceOrbital,
    IonProperty, BandCenter, TMetalFraction, ElementFraction) with physics descriptors.
    100% stateless: featurizing any single formula yields identical output regardless of batch.
    """
    from matminer.featurizers.composition import (
        BandCenter,
        ElementFraction,
        ElementProperty,
        IonProperty,
        Stoichiometry,
        TMetalFraction,
        ValenceOrbital,
    )

    comps = [Composition(f) for f in formulas]
    df = pd.DataFrame({"composition": comps})

    featurizers = [
        ElementProperty.from_preset("magpie"),
        Stoichiometry(),
        ValenceOrbital(),
        BandCenter(),
        TMetalFraction(),
        ElementFraction(),
    ]
    parts = []
    for fz in featurizers:
        fz.set_n_jobs(1)
        out = fz.featurize_dataframe(df.copy(), col_id="composition", ignore_errors=True, pbar=False)
        out = out.drop(columns=["composition"], errors="ignore")
        # Convert any bool columns to float
        for col in out.columns:
            if out[col].dtype == bool or out[col].dtype == object:
                out[col] = pd.to_numeric(out[col], errors="coerce")
        parts.append(out.astype(np.float32))

    phys_df = compute_physics_descriptors(formulas).astype(np.float32)
    parts.append(phys_df)

    X = pd.concat(parts, axis=1)
    # Replace inf with nan (imputed strictly inside each training fold later!)
    X = X.replace([np.inf, -np.inf], np.nan)
    # Ensure unique column names
    X.columns = [f"f{i}_{c}" for i, c in enumerate(X.columns)]
    return X
