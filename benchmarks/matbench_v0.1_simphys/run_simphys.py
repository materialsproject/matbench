"""Standalone reproduction script for SimPhys on MatBench v0.1 `matbench_steels`.

Source repository: https://github.com/simoje/SimPhys
License: MIT
"""

from __future__ import annotations

import gzip
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matbench.bench import MatbenchBenchmark
from tabicl import TabICLRegressor

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

# =============================================================================
# 1. Morinaga d-electron parameters (New PHACOMP): (Md_Fe_bcc, Md_Ni_fcc, Bo_bcc)
#    Reference: Morinaga et al., Superalloys 1984 / Mater. Trans. JIM
# =============================================================================
_MORINAGA_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "Ti": (2.497, 2.271, 2.325),
    "V":  (1.610, 1.543, 2.268),
    "Cr": (1.059, 1.142, 2.231),
    "Mn": (0.854, 0.957, 1.902),
    "Fe": (0.825, 0.858, 1.761),
    "Co": (0.755, 0.777, 1.668),
    "Ni": (0.661, 0.717, 1.551),
    "Cu": (0.637, 0.615, 1.361),
    "Zr": (3.074, 2.944, 2.551),
    "Nb": (2.335, 2.117, 2.523),
    "Mo": (1.663, 1.550, 2.451),
    "Hf": (3.159, 3.020, 2.577),
    "Ta": (2.486, 2.224, 2.570),
    "W":  (1.836, 1.655, 2.512),
    "Re": (1.294, 1.267, 2.094),
    "Ru": (1.006, 1.006, 1.700),
    "Al": (1.900, 1.900, 1.400),
    "Si": (1.900, 1.900, 1.350),
    "Sn": (2.100, 2.100, 1.300),
    "C":  (0.600, 0.600, 1.100),
    "N":  (0.550, 0.550, 1.050),
    "B":  (0.900, 0.900, 1.200),
}

# =============================================================================
# 2. Pure element mechanical & thermal constants: (G_GPa, K_GPa, Tm_K, r_pm)
#    Reference: Kittel / Smithells Metals Reference Book / ASM Handbook
# =============================================================================
_ELEM_MECH_CONSTS: Dict[str, Tuple[float, float, float, float]] = {
    "H":  (0.5,   0.2,   14.0,   37.0),
    "Li": (4.2,   11.0,  453.7,  152.0),
    "Be": (132.0, 130.0, 1560.0, 112.0),
    "B":  (200.0, 185.0, 2349.0, 87.0),
    "C":  (220.0, 200.0, 3823.0, 77.0),
    "N":  (10.0,  10.0,  63.1,   71.0),
    "O":  (5.0,   5.0,   54.4,   66.0),
    "Mg": (17.0,  45.0,  923.0,  160.0),
    "Al": (26.0,  76.0,  933.5,  143.0),
    "Si": (40.0,  100.0, 1687.0, 118.0),
    "P":  (10.0,  11.0,  317.3,  110.0),
    "S":  (5.0,   7.7,   388.4,  103.0),
    "Ca": (7.4,   17.0,  1115.0, 197.0),
    "Sc": (29.0,  57.0,  1814.0, 162.0),
    "Ti": (44.0,  110.0, 1941.0, 147.0),
    "V":  (47.0,  160.0, 2183.0, 134.0),
    "Cr": (115.0, 160.0, 2180.0, 128.0),
    "Mn": (81.0,  120.0, 1519.0, 127.0),
    "Fe": (82.0,  170.0, 1811.0, 126.0),
    "Co": (75.0,  180.0, 1768.0, 125.0),
    "Ni": (76.0,  180.0, 1728.0, 124.0),
    "Cu": (48.0,  140.0, 1357.8, 128.0),
    "Zn": (43.0,  70.0,  692.7,  134.0),
    "Ga": (37.0,  56.0,  302.9,  135.0),
    "Ge": (41.0,  75.0,  1211.4, 122.0),
    "Y":  (26.0,  41.0,  1799.0, 180.0),
    "Zr": (33.0,  91.0,  2128.0, 160.0),
    "Nb": (38.0,  170.0, 2750.0, 146.0),
    "Mo": (126.0, 230.0, 2896.0, 139.0),
    "Ru": (173.0, 220.0, 2607.0, 134.0),
    "Rh": (150.0, 275.0, 2237.0, 134.0),
    "Pd": (44.0,  180.0, 1828.0, 137.0),
    "Ag": (30.0,  100.0, 1234.9, 144.0),
    "In": (4.0,   42.0,  429.7,  167.0),
    "Sn": (18.0,  58.0,  505.1,  158.0),
    "Sb": (20.0,  42.0,  903.8,  159.0),
    "La": (14.0,  28.0,  1193.0, 187.0),
    "Ce": (14.0,  22.0,  1068.0, 182.0),
    "Nd": (16.0,  32.0,  1297.0, 181.0),
    "Gd": (22.0,  38.0,  1585.0, 180.0),
    "Hf": (30.0,  110.0, 2506.0, 159.0),
    "Ta": (69.0,  200.0, 3290.0, 146.0),
    "W":  (161.0, 310.0, 3695.0, 139.0),
    "Re": (178.0, 370.0, 3459.0, 137.0),
    "Ir": (210.0, 320.0, 2719.0, 136.0),
    "Pt": (61.0,  230.0, 2041.4, 139.0),
    "Au": (27.0,  180.0, 1337.3, 144.0),
    "Pb": (5.6,   46.0,  600.6,  175.0),
    "Bi": (12.0,  31.0,  544.7,  170.0),
}

# =============================================================================
# 3. Miedema binary liquid mixing enthalpies Delta H_ij^mix (kJ/mol)
#    Reference: Takeuchi & Inoue, Mater. Trans. 46(12), 2817-2829 (2005)
# =============================================================================
_MIEDEMA_PAIRS: Dict[Tuple[str, str], float] = {
    ("Fe", "C"): -50.0,  ("Fe", "N"): -87.0,  ("Fe", "B"): -26.0,  ("Fe", "Si"): -35.0,
    ("Fe", "P"): -39.5,  ("Fe", "S"): -11.0,  ("Fe", "Al"): -11.0, ("Fe", "Ti"): -17.0,
    ("Fe", "V"): -7.0,   ("Fe", "Cr"): -1.0,  ("Fe", "Mn"): 0.0,   ("Fe", "Co"): -1.0,
    ("Fe", "Ni"): -2.0,  ("Fe", "Cu"): 13.0,  ("Fe", "Zn"): 4.0,   ("Fe", "Zr"): -25.0,
    ("Fe", "Nb"): -16.0, ("Fe", "Mo"): -2.0,  ("Fe", "Hf"): -21.0, ("Fe", "Ta"): -15.0,
    ("Fe", "W"): 0.0,    ("Fe", "Re"): 0.0,   ("Fe", "Sn"): 11.0,  ("Fe", "Mg"): 18.0,
    ("Ni", "C"): -39.0,  ("Ni", "N"): -69.0,  ("Ni", "B"): -24.0,  ("Ni", "Si"): -40.0,
    ("Ni", "Al"): -22.0, ("Ni", "Ti"): -35.0, ("Ni", "V"): -18.0,  ("Ni", "Cr"): -7.0,
    ("Ni", "Mn"): -8.0,  ("Ni", "Co"): 0.0,   ("Ni", "Cu"): 4.0,   ("Ni", "Zn"): -9.0,
    ("Ni", "Zr"): -49.0, ("Ni", "Nb"): -30.0, ("Ni", "Mo"): -7.0,  ("Ni", "Hf"): -42.0,
    ("Ni", "Ta"): -29.0, ("Ni", "W"): -3.0,   ("Ni", "Re"): 2.0,   ("Ni", "Ru"): 0.0,
    ("Ni", "Pt"): -5.0,  ("Ni", "Mg"): -4.0,  ("Ni", "Sn"): -4.0,
    ("Co", "C"): -42.0,  ("Co", "N"): -75.0,  ("Co", "B"): -24.0,  ("Co", "Si"): -38.0,
    ("Co", "Al"): -19.0, ("Co", "Ti"): -28.0, ("Co", "V"): -14.0,  ("Co", "Cr"): -4.0,
    ("Co", "Mn"): -5.0,  ("Co", "Cu"): 6.0,   ("Co", "Zr"): -41.0, ("Co", "Nb"): -25.0,
    ("Co", "Mo"): -5.0,  ("Co", "Hf"): -35.0, ("Co", "Ta"): -24.0, ("Co", "W"): -1.0,
    ("Co", "Re"): 2.0,
    ("Cr", "C"): -61.0,  ("Cr", "N"): -107.0, ("Cr", "B"): -31.0,  ("Cr", "Si"): -37.0,
    ("Cr", "Al"): -10.0, ("Cr", "Ti"): -7.0,  ("Cr", "V"): -2.0,   ("Cr", "Mn"): 2.0,
    ("Cr", "Cu"): 12.0,  ("Cr", "Zr"): -12.0, ("Cr", "Nb"): -7.0,  ("Cr", "Mo"): 0.0,
    ("Cr", "Hf"): -9.0,  ("Cr", "Ta"): -7.0,  ("Cr", "W"): 1.0,    ("Cr", "Re"): -4.0,
    ("Ti", "C"): -109.0, ("Ti", "N"): -190.0, ("Ti", "B"): -58.0,  ("Ti", "Si"): -66.0,
    ("Ti", "Al"): -30.0, ("Ti", "V"): -2.0,   ("Ti", "Mn"): -8.0,  ("Ti", "Cu"): -9.0,
    ("Ti", "Zr"): 0.0,   ("Ti", "Nb"): 2.0,   ("Ti", "Mo"): -4.0,  ("Ti", "Hf"): 0.0,
    ("Ti", "Ta"): 1.0,   ("Ti", "W"): -6.0,   ("Ti", "Sn"): -21.0, ("Ti", "O"): -230.0,
    ("V", "C"): -82.0,   ("V", "N"): -143.0,  ("V", "B"): -42.0,   ("V", "Si"): -48.0,
    ("V", "Al"): -16.0,  ("V", "Mn"): -1.0,   ("V", "Cu"): 5.0,    ("V", "Nb"): -1.0,
    ("V", "Mo"): 0.0,    ("V", "Ta"): -1.0,   ("V", "W"): -1.0,
    ("Nb", "C"): -102.0, ("Nb", "N"): -174.0, ("Nb", "B"): -54.0,  ("Nb", "Si"): -56.0,
    ("Nb", "Al"): -18.0, ("Nb", "Mo"): -6.0,  ("Nb", "Ta"): 0.0,   ("Nb", "W"): -8.0,
    ("Nb", "Zr"): 4.0,   ("Nb", "Hf"): 4.0,   ("Nb", "Cu"): 3.0,
    ("Ta", "C"): -101.0, ("Ta", "N"): -173.0, ("Ta", "B"): -54.0,  ("Ta", "Si"): -56.0,
    ("Ta", "Al"): -19.0, ("Ta", "Mo"): -5.0,  ("Ta", "W"): -7.0,   ("Ta", "Re"): -24.0,
    ("Mo", "C"): -67.0,  ("Mo", "N"): -115.0, ("Mo", "B"): -34.0,  ("Mo", "Si"): -35.0,
    ("Mo", "Al"): -5.0,  ("Mo", "Mn"): 5.0,   ("Mo", "W"): 0.0,    ("Mo", "Re"): -7.0,
    ("W", "C"): -60.0,   ("W", "N"): -103.0,  ("W", "B"): -31.0,   ("W", "Si"): -31.0,
    ("W", "Al"): -2.0,   ("W", "Re"): -4.0,   ("W", "Cu"): 22.0,
    ("Zr", "C"): -131.0, ("Zr", "N"): -233.0, ("Zr", "B"): -71.0,  ("Zr", "Si"): -84.0,
    ("Zr", "Al"): -44.0, ("Zr", "Cu"): -23.0, ("Zr", "Sn"): -43.0, ("Zr", "Hf"): 0.0,
    ("Al", "Si"): -19.0, ("Al", "Mg"): -2.0,  ("Al", "Cu"): -1.0,  ("Al", "Zn"): 1.0,
    ("Al", "Mn"): -19.0, ("Al", "C"): -36.0,  ("Al", "N"): -92.0,  ("Al", "Sc"): -38.0,
    ("Al", "Li"): -4.0,  ("Al", "Sn"): 4.0,   ("Al", "Hf"): -39.0,
    ("Mg", "Zn"): -4.0,  ("Mg", "Cu"): -3.0,  ("Mg", "Si"): -26.0, ("Mg", "Mn"): 10.0,
    ("Mg", "Ca"): -6.0,  ("Mg", "Y"): -6.0,   ("Mg", "Nd"): -6.0,  ("Mg", "Ce"): -7.0,
    ("Mg", "Gd"): -6.0,  ("Mg", "Zr"): 6.0,   ("Mg", "Sn"): -9.0,
    ("Cu", "Zn"): 1.0,   ("Cu", "Sn"): 7.0,   ("Cu", "Si"): -19.0, ("Cu", "Mn"): 4.0,
    ("Cu", "P"): -17.5,  ("Cu", "Pb"): 15.0,  ("Cu", "Ag"): 2.0,
    ("Mn", "C"): -66.0,  ("Mn", "N"): -119.0, ("Mn", "Si"): -45.0, ("Mn", "S"): -45.0,
    ("Mn", "Nb"): -4.0,  ("Mn", "W"): 6.0,    ("C", "Si"): -39.0,  ("N", "Si"): -81.0,
    ("C", "N"): -2.0,
    ("Sn", "Ag"): -3.0,  ("Sn", "Bi"): 1.0,   ("Sn", "Pb"): 2.0,   ("Sn", "Sb"): -1.0,
    ("Sn", "In"): 0.0,   ("Sn", "Zn"): 1.0,
}

_MIEDEMA_SYM: Dict[Tuple[str, str], float] = {}
for (a, b), val in _MIEDEMA_PAIRS.items():
    _MIEDEMA_SYM[(a, b)] = val
    _MIEDEMA_SYM[(b, a)] = val

_INTERSTITIALS = {"C", "N", "B", "O", "H"}
_STRONG_CARBIDE_FORMERS = {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W", "Cr"}
_REFRACTORY_ELS = {"W", "Mo", "Ta", "Nb", "Re", "Hf", "V"}
_PRECIP_FORMERS = {"Al", "Ti", "Nb", "Ta", "Cu", "Si", "Mg", "Zn"}
_TRANSITION_3D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}
_TRANSITION_4D5D = {"Y", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "Hf", "Ta", "W", "Re", "Ir", "Pt", "Au"}

CORE_PHYSICS_NAMES: List[str] = [
    "phys_delta_r",
    "phys_s_mix_over_r",
    "phys_vec",
    "phys_en_std",
    "phys_n_elements",
]

METALLURGY_FEATURE_NAMES: List[str] = [
    # 1. Morinaga d-electron parameters
    "met_md_fe_mean",
    "met_md_fe_std",
    "met_md_ni_mean",
    "met_bo_mean",
    "met_bo_std",
    # 2. Miedema mixing enthalpy & solid-solution criteria
    "met_dh_mix_kj",
    "met_dh_mix_abs",
    "met_dh_mix_std",
    "met_dh_min_pair_weighted",
    "met_dh_max_pair_weighted",
    "met_omega_param",
    # 3. Labusch mismatch & Voigt/Reuss mixing bounds
    "met_G_voigt_gpa",
    "met_G_reuss_gpa",
    "met_G_voigt_reuss_diff",
    "met_K_voigt_gpa",
    "met_pugh_K_over_G",
    "met_delta_G",
    "met_labusch_mismatch",
    "met_Tm_voigt_K",
    "met_Tm_reuss_K",
    "met_Tm_std_K",
    # 4. Classical phase-transformation & precipitation indices
    "met_Cr_eq_wt",
    "met_Ni_eq_wt",
    "met_Cr_Ni_eq_ratio",
    "met_Ms_andrews_C",
    "met_Ae1_approx_C",
    "met_Ae3_approx_C",
    "met_maraging_Ni_TiAl",
    "met_maraging_Co_Mo",
    "met_precip_ratio",
    "met_carbide_former_at",
    "met_carbide_to_CN_ratio",
    "met_excess_CN_at",
    # 5. Element groups & interstitial power-law terms
    "met_host_at_frac",
    "met_solute_at_frac",
    "met_interstitial_at",
    "met_sqrt_C_at",
    "met_sqrt_N_at",
    "met_refractory_at",
    "met_precip_former_at",
    "met_3d_at",
    "met_4d5d_at",
    # 6. Stoichiometry-limited precipitates & host-relative c^(2/3) distortion
    "met_stoich_Ni3Ti",
    "met_stoich_Ni3Al",
    "met_stoich_NiAl_B2",
    "met_stoich_M2C",
    "met_stoich_MC",
    "met_stoich_Fe2Mo_Laves",
    "met_stoich_Co_Mo_synergy",
    "met_stoich_Co_TiAl_synergy",
    "met_total_precip_drive",
    "met_CE_IIW_wt",
    "met_SFE_schramm",
    "met_FeNiCo_matrix_wt",
    "met_Ni_to_Co_ratio",
    "met_solute_r_distort_host",
    "met_solute_G_distort_host",
    "met_solute_en_distort_host",
]


def _element_vec(el: Element) -> Optional[float]:
    """Total valence electrons (including d-electrons for transition metals)."""
    try:
        fes = el.full_electronic_structure
        if not fes:
            return None
        max_n = max(n for n, _, _ in fes)
        val = 0
        for n, orb, cnt in fes:
            if n == max_n:
                val += cnt
            elif orb == "d" and n == max_n - 1 and (cnt < 10 or el.is_transition_metal or el.group in (11, 12)):
                val += cnt
        return float(val) if val > 0 else float(el.group)
    except Exception:
        try:
            return float(el.group)
        except Exception:
            return None


def compute_core_physics(comp: Optional[Composition]) -> np.ndarray:
    """Compute 5 universal periodic-table alloy physics descriptors."""
    if comp is None or len(comp.elements) == 0:
        return np.full(len(CORE_PHYSICS_NAMES), np.nan, dtype=float)

    frac = comp.fractional_composition
    el_amt = frac.get_el_amt_dict()
    total = sum(el_amt.values())
    if total <= 0:
        return np.full(len(CORE_PHYSICS_NAMES), np.nan, dtype=float)

    radii, radii_w = [], []
    vecs, vecs_w = [], []
    ens, ens_w = [], []
    s_mix = 0.0
    n_active = 0

    for el in frac.elements:
        c = float(el_amt[el.symbol]) / total
        if c <= 0.0:
            continue
        if c >= 1e-3:
            n_active += 1
        s_mix -= c * math.log(c)

        r = el.atomic_radius
        if r is None:
            r = getattr(el, "atomic_radius_calculated", None)
        if r is None:
            r = getattr(el, "van_der_waals_radius", None)
        if r is not None and np.isfinite(float(r)) and float(r) > 0:
            radii.append(float(r))
            radii_w.append(c)

        vec_val = _element_vec(el)
        if vec_val is not None:
            vecs.append(vec_val)
            vecs_w.append(c)

        en = el.X
        if en is not None and np.isfinite(float(en)):
            ens.append(float(en))
            ens_w.append(c)

    if radii_w and sum(radii_w) > 0:
        rw = np.array(radii_w, dtype=float)
        rw /= rw.sum()
        ra = np.array(radii, dtype=float)
        r_bar = float(np.dot(rw, ra))
        delta_r = float(np.sqrt(np.dot(rw, (1.0 - ra / r_bar) ** 2))) if r_bar > 0 else np.nan
    else:
        delta_r = np.nan

    if vecs_w and sum(vecs_w) > 0:
        vw = np.array(vecs_w, dtype=float)
        vw /= vw.sum()
        vec_mean = float(np.dot(vw, np.array(vecs, dtype=float)))
    else:
        vec_mean = np.nan

    if ens_w and sum(ens_w) > 0:
        ew = np.array(ens_w, dtype=float)
        ew /= ew.sum()
        ea = np.array(ens, dtype=float)
        en_mean = float(np.dot(ew, ea))
        en_std = float(np.sqrt(max(0.0, float(np.dot(ew, (ea - en_mean) ** 2)))))
    else:
        en_std = np.nan

    return np.array([delta_r, s_mix, vec_mean, en_std, float(n_active)], dtype=float)


def compute_metallurgy_descriptors(comp: Optional[Composition]) -> np.ndarray:
    """Compute 58 analytical physical-metallurgy descriptors for a single Composition."""
    n_out = len(METALLURGY_FEATURE_NAMES)
    if comp is None or len(comp.elements) == 0:
        return np.full(n_out, np.nan, dtype=float)

    frac = comp.fractional_composition
    at_dict = {str(el): float(amt) for el, amt in frac.get_el_amt_dict().items() if float(amt) > 0}
    total_at = sum(at_dict.values())
    if total_at <= 0:
        return np.full(n_out, np.nan, dtype=float)
    at_dict = {k: v / total_at for k, v in at_dict.items()}

    wt_dict: Dict[str, float] = {}
    for sym in at_dict:
        try:
            wt_dict[sym] = float(comp.get_wt_fraction(sym)) * 100.0
        except Exception:
            wt_dict[sym] = 0.0

    els = list(at_dict.keys())
    cs = np.array([at_dict[e] for e in els], dtype=float)

    # 1. Morinaga d-electron parameters
    md_fe_v, md_ni_v, bo_v, w_mor = [], [], [], []
    for e, c in at_dict.items():
        p = _MORINAGA_PARAMS.get(e)
        if p is not None:
            md_fe_v.append(p[0])
            md_ni_v.append(p[1])
            bo_v.append(p[2])
            w_mor.append(c)
    if w_mor and sum(w_mor) > 0:
        wm = np.array(w_mor, dtype=float)
        wm /= wm.sum()
        mf = np.array(md_fe_v, dtype=float)
        mn = np.array(md_ni_v, dtype=float)
        bv = np.array(bo_v, dtype=float)
        md_fe_mean = float(np.dot(wm, mf))
        md_fe_std = float(np.sqrt(max(0.0, float(np.dot(wm, (mf - md_fe_mean) ** 2)))))
        md_ni_mean = float(np.dot(wm, mn))
        bo_mean = float(np.dot(wm, bv))
        bo_std = float(np.sqrt(max(0.0, float(np.dot(wm, (bv - bo_mean) ** 2)))))
    else:
        md_fe_mean = md_fe_std = md_ni_mean = bo_mean = bo_std = np.nan

    # 2. Miedema binary mixing enthalpy & Omega
    dh_mix = 0.0
    pair_vals: List[float] = []
    pair_weights: List[float] = []
    min_pair_w = 0.0
    max_pair_w = 0.0
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            hij = _MIEDEMA_SYM.get((els[i], els[j]), 0.0)
            wij = 4.0 * cs[i] * cs[j]
            dh_mix += wij * hij
            pair_vals.append(hij)
            pair_weights.append(wij)
            sc_h = hij * math.sqrt(cs[i] * cs[j])
            if sc_h < min_pair_w:
                min_pair_w = sc_h
            if sc_h > max_pair_w:
                max_pair_w = sc_h

    if pair_weights and sum(pair_weights) > 0:
        pw = np.array(pair_weights, dtype=float)
        pw /= pw.sum()
        pv = np.array(pair_vals, dtype=float)
        pmean = float(np.dot(pw, pv))
        dh_std = float(np.sqrt(max(0.0, float(np.dot(pw, (pv - pmean) ** 2)))))
    else:
        dh_std = 0.0

    R_kj = 8.314462618e-3
    s_mix_kj = -R_kj * sum(c * math.log(c) for c in cs if c > 0)

    # 3. Voigt/Reuss moduli & Labusch mismatch
    g_list, k_list, tm_list, r_list, w_mech = [], [], [], [], []
    for e, c in at_dict.items():
        mc = _ELEM_MECH_CONSTS.get(e)
        if mc is not None:
            g_list.append(mc[0])
            k_list.append(mc[1])
            tm_list.append(mc[2])
            r_list.append(mc[3])
            w_mech.append(c)

    if w_mech and sum(w_mech) > 0:
        ww = np.array(w_mech, dtype=float)
        ww /= ww.sum()
        ga = np.array(g_list, dtype=float)
        ka = np.array(k_list, dtype=float)
        tma = np.array(tm_list, dtype=float)
        ra = np.array(r_list, dtype=float)

        g_voigt = float(np.dot(ww, ga))
        g_reuss = float(1.0 / max(1e-9, float(np.dot(ww, 1.0 / np.maximum(ga, 1e-3)))))
        g_diff = g_voigt - g_reuss
        k_voigt = float(np.dot(ww, ka))
        pugh = k_voigt / max(g_voigt, 1e-3)
        delta_g = float(np.sqrt(max(0.0, float(np.dot(ww, (1.0 - ga / max(g_voigt, 1e-3)) ** 2)))))
        r_bar = float(np.dot(ww, ra))
        delta_r = float(np.sqrt(max(0.0, float(np.dot(ww, (1.0 - ra / max(r_bar, 1e-3)) ** 2)))))
        labusch = math.sqrt(delta_g ** 2 + (16.0 * delta_r) ** 2)

        tm_voigt = float(np.dot(ww, tma))
        tm_reuss = float(1.0 / max(1e-9, float(np.dot(ww, 1.0 / np.maximum(tma, 1.0)))))
        tm_std = float(np.sqrt(max(0.0, float(np.dot(ww, (tma - tm_voigt) ** 2)))))
        omega = min((tm_voigt * s_mix_kj) / (abs(dh_mix) + 0.05), 500.0)
    else:
        g_voigt = g_reuss = g_diff = k_voigt = pugh = delta_g = labusch = np.nan
        tm_voigt = tm_reuss = tm_std = omega = np.nan

    # 4. Classical phase-transformation & strengthening indices
    w = lambda sym: wt_dict.get(sym, 0.0)
    a = lambda sym: at_dict.get(sym, 0.0)

    cr_eq = w("Cr") + w("Mo") + 1.5 * w("Si") + 0.5 * w("Nb") + 2.0 * w("Ti") + 1.5 * w("Al") + 0.5 * w("W") + w("V")
    ni_eq = w("Ni") + 30.0 * (w("C") + w("N")) + 0.5 * w("Mn") + 0.3 * w("Cu") + 0.5 * w("Co")
    cr_ni_ratio = cr_eq / (ni_eq + 1.0)

    ms_c = (
        539.0 - 423.0 * w("C") - 30.4 * w("Mn") - 17.7 * w("Ni") - 12.1 * w("Cr")
        - 7.5 * w("Mo") - 7.5 * w("Si") + 10.0 * w("Co") + 30.0 * w("Al")
    )
    ae1_c = 723.0 - 10.7 * w("Mn") - 16.9 * w("Ni") + 29.1 * w("Si") + 16.9 * w("Cr") + 290.0 * w("As") + 6.38 * w("W")
    ae3_c = (
        910.0 - 203.0 * math.sqrt(max(0.0, w("C"))) - 15.2 * w("Ni") + 44.7 * w("Si")
        + 104.0 * w("V") + 31.5 * w("Mo") + 13.1 * w("W") - 30.0 * w("Mn")
        - 11.0 * w("Cr") - 20.0 * w("Cu") + 700.0 * w("P") + 400.0 * w("Al") + 400.0 * w("Ti")
    )

    maraging_ni_tial = w("Ni") * (w("Ti") + w("Al"))
    maraging_co_mo = w("Co") * w("Mo")
    precip_ratio = (w("Ti") + w("Al") + w("Nb") + w("Mo")) / (w("Fe") + w("Ni") + w("Co") + 1.0)

    carbide_former_at = sum(a(e) for e in _STRONG_CARBIDE_FORMERS)
    cn_at = a("C") + a("N")
    carbide_to_cn = min(carbide_former_at / (cn_at + 1e-4), 200.0)
    excess_cn_at = max(0.0, cn_at - carbide_former_at)

    # 5. Element groups & interstitial terms
    host_at = float(np.max(cs))
    solute_at = 1.0 - host_at
    interstitial_at = sum(a(e) for e in _INTERSTITIALS)
    sqrt_c_at = math.sqrt(max(0.0, a("C")))
    sqrt_n_at = math.sqrt(max(0.0, a("N")))
    refractory_at = sum(a(e) for e in _REFRACTORY_ELS)
    precip_former_at = sum(a(e) for e in _PRECIP_FORMERS)
    el_3d_at = sum(a(e) for e in _TRANSITION_3D)
    el_4d5d_at = sum(a(e) for e in _TRANSITION_4D5D)

    # 6. Stoichiometry-limited precipitates & host-relative c^(2/3) distortion
    stoich_ni3ti = min(a("Ni") / 3.0, a("Ti"))
    stoich_ni3al = min(a("Ni") / 3.0, a("Al"))
    stoich_nial = min(a("Ni"), a("Al"))
    stoich_m2c = min(a("Mo") + a("W") + a("V") + 0.35 * a("Cr"), 2.0 * a("C"))
    stoich_mc = min(a("Ti") + a("Nb") + a("V") + a("Ta"), a("C") + a("N"))
    stoich_fe2mo = min(a("Fe") / 2.0, a("Mo") + a("W"))
    co_mo_syn = w("Co") * math.sqrt(max(0.0, w("Mo") + 0.5 * w("W")))
    co_tial_syn = w("Co") * math.sqrt(max(0.0, w("Ti") + w("Al")))
    total_precip_drive = math.sqrt(max(0.0, stoich_ni3ti + stoich_ni3al + stoich_m2c + stoich_mc + 0.5 * stoich_fe2mo))

    ce_iiw = w("C") + w("Mn") / 6.0 + (w("Cr") + w("Mo") + w("V")) / 5.0 + (w("Ni") + w("Cu")) / 15.0
    sfe_schramm = -53.0 + 6.2 * w("Ni") + 0.7 * w("Cr") + 3.2 * w("Mn") + 9.3 * w("Mo")
    fenico_wt = w("Fe") + w("Ni") + w("Co")
    ni_to_co = (w("Ni") + 0.1) / (w("Co") + 0.1)

    host_el = max(at_dict.items(), key=lambda kv: kv[1])[0]
    host_mc = _ELEM_MECH_CONSTS.get(host_el)
    try:
        host_en = float(Element(host_el).X)
    except Exception:
        host_en = np.nan

    r_dist = 0.0
    g_dist = 0.0
    en_dist = 0.0
    for e, c in at_dict.items():
        if e == host_el or c <= 0:
            continue
        cw = c ** (2.0 / 3.0)
        mc = _ELEM_MECH_CONSTS.get(e)
        if host_mc is not None and mc is not None:
            r_dist += cw * abs(mc[3] - host_mc[3]) / max(host_mc[3], 1.0)
            g_dist += cw * abs(mc[0] - host_mc[0]) / max(host_mc[0], 1.0)
        if math.isfinite(host_en):
            try:
                een = float(Element(e).X)
                if math.isfinite(een):
                    en_dist += cw * abs(een - host_en)
            except Exception:
                pass

    return np.array(
        [
            md_fe_mean, md_fe_std, md_ni_mean, bo_mean, bo_std,
            dh_mix, abs(dh_mix), dh_std, min_pair_w, max_pair_w, omega,
            g_voigt, g_reuss, g_diff, k_voigt, pugh, delta_g, labusch,
            tm_voigt, tm_reuss, tm_std,
            cr_eq, ni_eq, cr_ni_ratio, ms_c, ae1_c, ae3_c,
            maraging_ni_tial, maraging_co_mo, precip_ratio,
            carbide_former_at, carbide_to_cn, excess_cn_at,
            host_at, solute_at, interstitial_at, sqrt_c_at, sqrt_n_at,
            refractory_at, precip_former_at, el_3d_at, el_4d5d_at,
            stoich_ni3ti, stoich_ni3al, stoich_nial, stoich_m2c, stoich_mc,
            stoich_fe2mo, co_mo_syn, co_tial_syn, total_precip_drive,
            ce_iiw, sfe_schramm, fenico_wt, ni_to_co,
            r_dist, g_dist, en_dist,
        ],
        dtype=float,
    )


def _parse_formulas(formulas: Sequence[str]) -> List[Optional[Composition]]:
    comps: List[Optional[Composition]] = []
    for f in formulas:
        try:
            comps.append(Composition(str(f).strip()))
        except Exception:
            comps.append(None)
    return comps


def _extract_element_fractions(
    compositions: Sequence[Optional[Composition]],
    element_vocab: Sequence[str],
    *,
    include_wt: bool,
    include_sqrt: bool,
) -> pd.DataFrame:
    n = len(compositions)
    cols: Dict[str, np.ndarray] = {}
    for sym in element_vocab:
        cols[f"el_at_{sym}"] = np.zeros(n, dtype=float)
        if include_wt:
            cols[f"el_wt_{sym}"] = np.zeros(n, dtype=float)
        if include_sqrt:
            cols[f"el_sqrt_at_{sym}"] = np.zeros(n, dtype=float)

    for idx, comp in enumerate(compositions):
        if comp is None:
            continue
        frac = comp.fractional_composition.get_el_amt_dict()
        for sym in element_vocab:
            if sym in frac:
                av = float(frac[sym])
                cols[f"el_at_{sym}"][idx] = av
                if include_sqrt:
                    cols[f"el_sqrt_at_{sym}"][idx] = math.sqrt(max(0.0, av))
                if include_wt:
                    try:
                        cols[f"el_wt_{sym}"][idx] = float(comp.get_wt_fraction(sym)) * 100.0
                    except Exception:
                        pass
    return pd.DataFrame(cols)


class MetallurgyFeaturizer:
    """Composition-based metallurgical featurizer (sklearn-style fit / transform).

    Element vocabulary and non-constant descriptor masks are learned on the
    training split passed to ``fit()`` before transforming held-out formulas.
    """

    def __init__(
        self,
        *,
        include_wt: bool = True,
        include_sqrt: bool = False,
        include_descriptors: bool = True,
        min_element_count: int = 2,
    ) -> None:
        self.include_wt = bool(include_wt)
        self.include_sqrt = bool(include_sqrt)
        self.include_descriptors = bool(include_descriptors)
        self.min_element_count = int(min_element_count)
        self.element_vocab_: List[str] = []
        self.selected_metallurgy_cols_: List[str] = []

    def fit(self, formulas: Sequence[str]) -> "MetallurgyFeaturizer":
        comps = _parse_formulas(formulas)

        counts: Dict[str, int] = {}
        for c in comps:
            if c is None:
                continue
            for sym, amt in c.fractional_composition.get_el_amt_dict().items():
                if float(amt) > 0:
                    counts[str(sym)] = counts.get(str(sym), 0) + 1
        self.element_vocab_ = sorted([sym for sym, cnt in counts.items() if cnt >= self.min_element_count])

        if self.include_descriptors:
            met_mat = np.vstack([compute_metallurgy_descriptors(c) for c in comps])
            met_df = pd.DataFrame(met_mat, columns=METALLURGY_FEATURE_NAMES)
            selected: List[str] = []
            for col in METALLURGY_FEATURE_NAMES:
                arr = met_df[col].to_numpy(dtype=float)
                fin = arr[np.isfinite(arr)]
                if len(fin) >= 2 and float(np.std(fin)) > 1e-10:
                    selected.append(col)
            self.selected_metallurgy_cols_ = selected
        else:
            self.selected_metallurgy_cols_ = []
        return self

    def transform(self, formulas: Sequence[str]) -> pd.DataFrame:
        if not self.selected_metallurgy_cols_ and not self.element_vocab_:
            raise RuntimeError("MetallurgyFeaturizer must be fitted before calling transform().")

        comps = _parse_formulas(formulas)
        parts: List[pd.DataFrame] = []

        if self.include_descriptors:
            core_mat = np.vstack([compute_core_physics(c) for c in comps])
            parts.append(pd.DataFrame(core_mat, columns=CORE_PHYSICS_NAMES))

        if self.element_vocab_:
            parts.append(
                _extract_element_fractions(
                    comps,
                    self.element_vocab_,
                    include_wt=self.include_wt,
                    include_sqrt=self.include_sqrt,
                )
            )

        if self.include_descriptors and self.selected_metallurgy_cols_:
            met_mat = np.vstack([compute_metallurgy_descriptors(c) for c in comps])
            met_df = pd.DataFrame(met_mat, columns=METALLURGY_FEATURE_NAMES)
            parts.append(met_df[self.selected_metallurgy_cols_])

        out = pd.concat(parts, axis=1)
        return out.replace([np.inf, -np.inf], np.nan)

    def fit_transform(self, formulas: Sequence[str]) -> pd.DataFrame:
        return self.fit(formulas).transform(formulas)


def ensure_gzip_json(path: Path) -> None:
    raw = path.read_bytes()
    if not raw.startswith(b"\x1f\x8b"):
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(raw)
    with gzip.open(path, "rb") as fh:
        json.loads(fh.read().decode("utf-8"))


def run_simphys_matbench_steels(
    device: str = "cuda",
    n_estimators: int = 32,
    output_type: str = "median",
) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    mb = MatbenchBenchmark(subset=["matbench_steels"], autoload=False)
    mb.add_metadata(
        {
            "algorithm": "SimPhys",
            "author": "Simoje",
            "repository": "https://github.com/simoje/SimPhys",
            "architecture": "Physics-Informed Compositional Representation + TabICLv2 (BSD-3-Clause)",
            "output_type": output_type,
            "n_estimators": int(n_estimators),
            "target_scaling": "raw + log1p (equal average)",
        }
    )
    task = next(iter(mb.tasks))
    task.load()

    t0 = time.perf_counter()
    for fold in task.folds:
        tf = time.perf_counter()
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)
        y_tr = tr_out.to_numpy(dtype=float)

        feat = MetallurgyFeaturizer(include_wt=True, include_sqrt=False, include_descriptors=True)
        X_tr = feat.fit_transform(tr_in.astype(str).tolist()).to_numpy(dtype=np.float32)
        X_te = feat.transform(te_in.astype(str).tolist()).to_numpy(dtype=np.float32)

        raw_model = TabICLRegressor(device=device, n_estimators=n_estimators, random_state=42 + fold)
        raw_model.fit(X_tr, y_tr)
        p_raw = np.asarray(raw_model.predict(X_te, output_type=output_type), dtype=float).ravel()

        log_model = TabICLRegressor(device=device, n_estimators=n_estimators, random_state=142 + fold)
        log_model.fit(X_tr, np.log1p(y_tr))
        p_log = np.expm1(np.asarray(log_model.predict(X_te, output_type=output_type), dtype=float).ravel())

        preds = 0.5 * (p_raw + p_log)
        task.record(fold, preds)
        fs = task.results[f"fold_{fold}"]["scores"]
        print(
            f"[Fold {fold}] MAE={fs['mae']:6.2f} | RMSE={fs['rmse']:6.2f} | "
            f"MaxErr={fs['max_error']:6.2f} ({time.perf_counter()-tf:.1f}s)",
            flush=True,
        )

    out_path = Path(__file__).resolve().parent / "results.json.gz"
    mb.to_file(str(out_path))
    ensure_gzip_json(out_path)
    sc = task.scores
    print(f"Total runtime: {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"Official MAE : {sc['mae']['mean']:.4f} +/- {sc['mae']['std']:.4f} MPa", flush=True)
    print(f"Official RMSE: {sc['rmse']['mean']:.4f} MPa", flush=True)
    print(f"Peak MaxError: {sc['max_error']['max']:.4f} MPa", flush=True)
    print(f"Gzip archive : {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    run_simphys_matbench_steels()
