"""Analytical inorganic electronic-structure & bonding physics featurizer.

Encodes 157 composition-only descriptors grounded in solid-state chemistry and
electronic-band theory for metal/non-metal discrimination and experimental band
gap prediction—zero external DFT data and zero missing values across the
81-element inorganic periodic table:

1. Oxidation-state charge neutrality, minimum charge imbalance, and Pauling
   ionicity (16 dims).
2. Atomic frontier orbital energies: Mulliken electronegativity, Butler-Ginley
   band center, Pearson chemical hardness, charge-transfer gaps, and Herzfeld
   metallization / thermal-conductivity proxies (12 dims).
3. Period-aware s/p/d/f valence shells, unfilled orbital holes, and Mooser-Pearson
   8-N semiconductor octet rules (16 dims).
4. Electronegativity-aligned 4-slot anion-to-cation physical tensor—locking the
   strongest anion in slot 1 and strongest cation in slot 4 across 2-4 element
   compounds for smooth compositional manifolds (40 dims).
5. Zero-missing elemental distributions (wmean, wstd, range, MAD across 10 core
   atomic properties) and inorganic chemical-family fractions (48 dims).
6. Reduced-formula stoichiometry, Zintl / Heusler 8·18·24-electron closed-shell
   rules, Bloch-Wilson odd/even electron parity, ICSD oxidation-state preference
   quality, and NIST atomic ground-state HOMO/LUMO band edges (25 dims).
7. Optional train-only atomic and weight elemental fractions (`el_at_*`, `el_wt_*`).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element
from pymatgen.core.molecular_orbitals import MolecularOrbitals

_CHALCOGENS = frozenset({"O", "S", "Se", "Te"})
_HALOGENS = frozenset({"F", "Cl", "Br", "I"})
_PNICTOGENS = frozenset({"N", "P", "As", "Sb", "Bi"})
_METALLOIDS = frozenset({"B", "Si", "Ge", "As", "Sb", "Te"})
_ALKALI_ALKALINE = frozenset({"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"})
_RARE_EARTH = frozenset(
    {
        "Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
        "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Ac", "Th", "Pa", "U",
    }
)
_TRANSITION_METALS = frozenset(
    {
        "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
        "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    }
)

# 10 zero-missing core electronic/atomic properties across inorganic compounds
_STAT_PROPS: Tuple[str, ...] = (
    "mendeleev",
    "radius",
    "eneg",
    "I1",
    "EA",
    "tm_k",
    "vm",
    "row",
    "group",
    "log_k_th",
)

# Safe covalent/vdW fallback for rare noble gases missing empirical metallic radius (e.g., Xe)
_RADIUS_FALLBACK: Dict[str, float] = {
    "He": 0.31,
    "Ne": 0.38,
    "Ar": 0.71,
    "Kr": 0.88,
    "Xe": 1.08,
    "Rn": 1.20,
}


@lru_cache(maxsize=256)
def _inorganic_element_props(symbol: str) -> Dict[str, float]:
    """Return finite solid-state electronic properties for any element."""
    e = Element(symbol)
    nr = int(e.row)
    es = e.full_electronic_structure

    ns = float(sum(c for n, o, c in es if o == "s" and n == nr))
    np_ = float(sum(c for n, o, c in es if o == "p" and n == nr))
    nd = float(sum(c for n, o, c in es if o == "d" and n == nr - 1))
    nf = float(sum(c for n, o, c in es if o == "f" and n == nr - 2))

    vec_sp = ns + np_
    vec_spd = ns + np_ + nd
    # Bonding valence electrons: exclude core-like closed (n-1)d10 shell for p-block main-group elements
    vec_bond = (ns + np_) if np_ > 0.0 else (ns + nd)
    unfilled_s = (2.0 - ns) if (0.0 < ns < 2.0) else 0.0
    unfilled_p = (6.0 - np_) if (0.0 < np_ < 6.0) else 0.0
    unfilled_d = (10.0 - nd) if (0.0 < nd < 10.0) else 0.0
    unfilled_f = (14.0 - nf) if (0.0 < nf < 14.0) else 0.0

    r = e.atomic_radius
    if r is None or not np.isfinite(float(r)):
        r = _RADIUS_FALLBACK.get(symbol, e.atomic_radius_calculated or 1.40)

    eneg = e.X
    if eneg is None or not np.isfinite(float(eneg)):
        eneg = 2.60 if symbol in _RADIUS_FALLBACK else 1.80

    ie = e.ionization_energy
    ie_val = float(ie) if (ie is not None and np.isfinite(float(ie))) else 8.0

    ea = e.electron_affinity
    ea_val = float(ea) if (ea is not None and np.isfinite(float(ea))) else 0.0

    tm = e.melting_point
    tm_val = float(tm) if (tm is not None and np.isfinite(float(tm))) else 1200.0

    vm = e.molar_volume
    vm_val = float(vm) if (vm is not None and np.isfinite(float(vm))) else 12.0

    mend = e.mendeleev_no
    mend_val = float(mend) if (mend is not None and np.isfinite(float(mend))) else float(e.Z)

    k_th = e.thermal_conductivity
    k_val = float(k_th) if (k_th is not None and np.isfinite(float(k_th)) and float(k_th) >= 0.0) else 10.0

    # Mulliken absolute electronegativity & Pearson chemical hardness (eV)
    chi_m = 0.5 * (ie_val + max(ea_val, 0.0))
    eta = 0.5 * (ie_val - ea_val)

    return {
        "Z": float(e.Z),
        "mendeleev": mend_val,
        "radius": float(r),
        "eneg": float(eneg),
        "I1": ie_val,
        "EA": ea_val,
        "chi_m": chi_m,
        "eta": eta,
        "tm_k": tm_val,
        "vm": vm_val,
        "row": float(nr),
        "group": float(e.group),
        "log_k_th": float(np.log1p(k_val)),
        "ns": ns,
        "np": np_,
        "nd": nd,
        "nf": nf,
        "vec_sp": vec_sp,
        "vec_spd": vec_spd,
        "vec_bond": vec_bond,
        "unfilled_s": unfilled_s,
        "unfilled_p": unfilled_p,
        "unfilled_d": unfilled_d,
        "unfilled_tot": unfilled_s + unfilled_p + unfilled_d + unfilled_f,
    }


@lru_cache(maxsize=256)
def _oxi_states_cached(symbol: str) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Return (common_nonzero_oxi, icsd_extended_nonzero_oxi) tuples for fast neutrality checks."""
    e = Element(symbol)
    c_ox = tuple(dict.fromkeys([int(q) for q in e.common_oxidation_states if q != 0])) or (0,)
    i_ox_raw = [int(q) for q in e.icsd_oxidation_states if q != 0] + list(c_ox)
    i_ox = tuple(dict.fromkeys(i_ox_raw))[:6] or (0,)
    return c_ox, i_ox


def _solve_charge_neutrality(
    syms: List[str],
    fracs: np.ndarray,
    use_icsd: bool = False,
) -> Tuple[float, float, Tuple[int, ...] | None]:
    """Check whether nonzero oxidation states balance nominal composition charge."""
    states = [_oxi_states_cached(s)[1 if use_icsd else 0] for s in syms]
    combos: List[Tuple[int, ...]] = [()]
    for st in states:
        combos = [c + (q,) for c in combos for q in st]
        if len(combos) > 1500:
            combos = combos[:1500]

    best_abs = 1e9
    best_qs: Optional[Tuple[int, ...]] = None
    for qs in combos:
        if not (any(q > 0 for q in qs) and any(q < 0 for q in qs)):
            continue
        net = sum(float(f) * q for f, q in zip(fracs, qs))
        an = abs(net)
        if an < best_abs:
            best_abs = an
            best_qs = qs
        if an < 1e-4:
            return 1.0, 0.0, qs

    if best_qs is None:
        return 0.0, 2.0, None
    return 0.0, float(min(best_abs, 4.0)), best_qs


_ORBITAL_CHAR_CODE: Dict[str, float] = {"s": 0.0, "p": 1.0, "d": 2.0, "f": 3.0}


@lru_cache(maxsize=8192)
def _nist_ao_band_edges(integer_formula: str) -> Tuple[float, float, float, float, float, float]:
    """Compute NIST 1997 atomic-orbital HOMO/LUMO band-edge features safely."""
    try:
        edges = MolecularOrbitals(integer_formula).band_edges
        homo = edges.get("HOMO")
        lumo = edges.get("LUMO")
        if homo is None:
            return (-1.0, 0.0, -1.0, 0.0, 0.0, 0.0)
        hc = _ORBITAL_CHAR_CODE.get(str(homo[1])[-1], -1.0)
        he = float(homo[2]) if (homo[2] is not None and np.isfinite(float(homo[2]))) else 0.0
        if lumo is None:
            # Closed noble-gas shell with no tabulated higher unoccupied orbital
            return (hc, he, -1.0, 0.0, float(-he), 0.0)
        lc = _ORBITAL_CHAR_CODE.get(str(lumo[1])[-1], -1.0)
        le = float(lumo[2]) if (lumo[2] is not None and np.isfinite(float(lumo[2]))) else 0.0
        gap = float(le - he)
        is_metal = 1.0 if bool(edges.get("metal", False)) else 0.0
        return (hc, he, lc, le, gap, is_metal)
    except Exception:
        return (-1.0, 0.0, -1.0, 0.0, 0.0, 0.0)


def _build_feature_names() -> List[str]:
    names: List[str] = [
        # Module A: Charge neutrality, oxidation states, Pauling ionicity & stoichiometry (16 dims)
        "el_bal_common",
        "el_bal_icsd",
        "el_min_imb_common",
        "el_min_imb_icsd",
        "el_best_oxi_pos_max",
        "el_best_oxi_neg_min",
        "el_best_oxi_span",
        "el_best_oxi_abs_wmean",
        "el_pauling_ionicity_max",
        "el_pauling_ionicity_wmean",
        "el_dchi_sq_max",
        "el_n_elements",
        "el_s_mix_over_R",
        "el_stoich_l2",
        "el_stoich_l3",
        "el_stoich_l5",
        # Module B: Atomic frontier orbital energies, band center & metallization (12 dims)
        "el_mulliken_chi_wmean",
        "el_mulliken_chi_wstd",
        "el_mulliken_chi_range",
        "el_butler_ginley_center",
        "el_hardness_wmean",
        "el_hardness_min",
        "el_hardness_max",
        "el_hardness_range",
        "el_anion_I1_minus_cation_EA",
        "el_cation_I1_minus_anion_EA",
        "el_herzfeld_vol_ratio",
        "el_nonmetal_eneg_share",
        # Module C: Valence shells, unfilled holes & Mooser-Pearson 8-N rules (16 dims)
        "el_ns_wmean",
        "el_np_wmean",
        "el_nd_wmean",
        "el_nf_wmean",
        "el_s_val_frac",
        "el_p_val_frac",
        "el_d_val_frac",
        "el_f_val_frac",
        "el_unfilled_s_wmean",
        "el_unfilled_p_wmean",
        "el_unfilled_d_wmean",
        "el_unfilled_tot_wmean",
        "el_vec_spd_wmean",
        "el_vec_spd_wstd",
        "el_dist_vec_sp_4",
        "el_dist_vec_sp_8",
    ]

    # Module D: Electronegativity-aligned 4-slot anion-to-cation tensor (40 dims)
    slot_keys = ("frac", "Z", "mendeleev", "radius", "eneg", "I1", "EA", "row", "group")
    for sname in ("an1", "mid1", "mid2", "cat1"):
        for key in slot_keys:
            names.append(f"el_{sname}_{key}")
    names.extend(
        [
            "el_r_cat_over_an",
            "el_dchi_an_cat",
            "el_dI1_an_cat",
            "el_an_to_cat_frac_ratio",
        ]
    )

    # Module E1: Zero-missing elemental distributions (10 x 4 = 40 dims)
    for prop in _STAT_PROPS:
        for stat in ("wmean", "wstd", "range", "mad"):
            names.append(f"el_{prop}_{stat}")

    # Module E2: Inorganic chemical-family fractions (8 dims)
    names.extend(
        [
            "el_frac_chalcogen",
            "el_frac_oxygen",
            "el_frac_halogen",
            "el_frac_pnictogen",
            "el_frac_metalloid",
            "el_frac_alkali_alkaline",
            "el_frac_transition_metal",
            "el_frac_rare_earth",
        ]
    )

    # Module F1: Reduced-formula stoichiometry, Zintl/Heusler closed shells & Bloch-Wilson parity (15 dims)
    names.extend(
        [
            "el_log_n_atoms_fu",
            "el_is_integer_fu",
            "el_vec_spd_fu",
            "el_vec_sp_fu",
            "el_dist_vec_mod8",
            "el_dist_vec_mod18",
            "el_dist_vec_mod24",
            "el_is_half_heusler_18e",
            "el_is_full_heusler_24e",
            "el_vec_per_anion",
            "el_dist_vec_anion_8",
            "el_bloch_wilson_z_parity",
            "el_bloch_wilson_vec_parity",
            "el_stoich_frac_deviation",
            "el_is_closed_shell_8_18_24",
        ]
    )

    # Module F2: ICSD oxidation-state preference quality & electronegativity sign alignment (4 dims)
    names.extend(
        [
            "el_oxi_best_rank_cost",
            "el_oxi_best_common_frac",
            "el_oxi_best_sign_align",
            "el_oxi_log_n_neutral",
        ]
    )

    # Module F3: NIST 1997 atomic ground-state HOMO/LUMO orbital band edges (6 dims)
    names.extend(
        [
            "el_ao_homo_orb",
            "el_ao_homo_energy",
            "el_ao_lumo_orb",
            "el_ao_lumo_energy",
            "el_ao_gap",
            "el_ao_is_metal",
        ]
    )
    return names


ELECTRONIC_FEATURE_NAMES: List[str] = _build_feature_names()


def compute_electronic_descriptors(comp: Composition) -> np.ndarray:
    """Compute 157 analytical inorganic electronic-structure descriptors from a Composition."""
    fdict = comp.fractional_composition.get_el_amt_dict()
    items = [(sym, float(fr)) for sym, fr in fdict.items() if fr > 1e-12]
    if not items:
        return np.zeros(len(ELECTRONIC_FEATURE_NAMES), dtype=np.float64)

    # Sort descending by Pauling electronegativity (tie-break Z desc): strongest anion -> strongest cation
    items.sort(
        key=lambda kv: (_inorganic_element_props(kv[0])["eneg"], _inorganic_element_props(kv[0])["Z"]),
        reverse=True,
    )
    syms = [kv[0] for kv in items]
    fracs = np.asarray([kv[1] for kv in items], dtype=np.float64)
    fracs = fracs / float(np.sum(fracs))
    props = [_inorganic_element_props(s) for s in syms]

    # Module A: Charge neutrality & Pauling ionicity
    bal_common, imb_common, qs_common = _solve_charge_neutrality(syms, fracs, use_icsd=False)
    bal_icsd, imb_icsd, qs_icsd = _solve_charge_neutrality(syms, fracs, use_icsd=True)
    best_qs = qs_common if bal_common > 0.5 else (qs_icsd if qs_icsd is not None else qs_common)
    if best_qs is not None:
        q_arr = np.asarray(best_qs, dtype=np.float64)
        oxi_pos_max = float(np.max(q_arr))
        oxi_neg_min = float(np.min(q_arr))
        oxi_span = oxi_pos_max - oxi_neg_min
        oxi_abs_wmean = float(np.sum(fracs * np.abs(q_arr)))
    else:
        oxi_pos_max = 0.0
        oxi_neg_min = 0.0
        oxi_span = 0.0
        oxi_abs_wmean = 0.0

    enegs = np.asarray([p["eneg"] for p in props], dtype=np.float64)
    dchi_max = float(enegs[0] - enegs[-1]) if len(enegs) > 1 else 0.0
    ionicity_max = float(1.0 - np.exp(-0.25 * (dchi_max ** 2)))
    pair_ion_sum = 0.0
    pair_w_sum = 0.0
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            w = float(fracs[i] * fracs[j])
            dc = float(enegs[i] - enegs[j])
            pair_ion_sum += w * float(1.0 - np.exp(-0.25 * (dc ** 2)))
            pair_w_sum += w
    ionicity_wmean = (pair_ion_sum / pair_w_sum) if pair_w_sum > 1e-12 else 0.0

    n_el = float(len(syms))
    s_mix_over_R = float(-np.sum(fracs * np.log(np.clip(fracs, 1e-15, 1.0))))
    stoich_l2 = float(np.linalg.norm(fracs, ord=2))
    stoich_l3 = float(np.linalg.norm(fracs, ord=3))
    stoich_l5 = float(np.linalg.norm(fracs, ord=5))

    # Module B: Frontier orbital energies, band center & metallization
    chi_ms = np.asarray([p["chi_m"] for p in props], dtype=np.float64)
    etas = np.asarray([p["eta"] for p in props], dtype=np.float64)
    radii = np.asarray([p["radius"] for p in props], dtype=np.float64)
    vms = np.asarray([p["vm"] for p in props], dtype=np.float64)

    chi_m_wm = float(np.sum(fracs * chi_ms))
    chi_m_ws = float(np.sqrt(np.sum(fracs * ((chi_ms - chi_m_wm) ** 2))))
    chi_m_rng = float(np.max(chi_ms) - np.min(chi_ms))
    # Butler-Ginley geometric mean absolute electronegativity (eV)
    bg_center = float(np.exp(np.sum(fracs * np.log(np.clip(chi_ms, 0.1, None)))))

    eta_wm = float(np.sum(fracs * etas))
    eta_min = float(np.min(etas))
    eta_max = float(np.max(etas))
    eta_rng = eta_max - eta_min

    # Anion (index 0) vs Cation (index -1) energy gaps
    an_I1_minus_cat_EA = float(props[0]["I1"] - props[-1]["EA"])
    cat_I1_minus_an_EA = float(props[-1]["I1"] - props[0]["EA"])

    # Herzfeld-Goldhammer atomic volume / molar volume ratio proxy
    r3_wm = float(np.sum(fracs * (radii ** 3)))
    vm_wm = float(np.sum(fracs * vms))
    herzfeld_ratio = (vm_wm / max(r3_wm, 1e-6))
    nonmetal_eneg_share = float(np.sum(fracs[enegs >= 2.0]))

    # Module C: Valence shells, unfilled holes & Mooser-Pearson 8-N rules
    ns_m = float(np.sum(fracs * np.asarray([p["ns"] for p in props])))
    np_m = float(np.sum(fracs * np.asarray([p["np"] for p in props])))
    nd_m = float(np.sum(fracs * np.asarray([p["nd"] for p in props])))
    nf_m = float(np.sum(fracs * np.asarray([p["nf"] for p in props])))
    val_tot = max(ns_m + np_m + nd_m + nf_m, 1e-8)

    us_m = float(np.sum(fracs * np.asarray([p["unfilled_s"] for p in props])))
    up_m = float(np.sum(fracs * np.asarray([p["unfilled_p"] for p in props])))
    ud_m = float(np.sum(fracs * np.asarray([p["unfilled_d"] for p in props])))
    ut_m = float(np.sum(fracs * np.asarray([p["unfilled_tot"] for p in props])))

    vec_spd_arr = np.asarray([p["vec_spd"] for p in props], dtype=np.float64)
    vec_sp_arr = np.asarray([p["vec_sp"] for p in props], dtype=np.float64)
    vec_spd_wm = float(np.sum(fracs * vec_spd_arr))
    vec_spd_ws = float(np.sqrt(np.sum(fracs * ((vec_spd_arr - vec_spd_wm) ** 2))))
    vec_sp_wm = float(np.sum(fracs * vec_sp_arr))
    dist_vec4 = abs(vec_sp_wm - 4.0)
    dist_vec8 = abs(vec_sp_wm - 8.0)

    feats: List[float] = [
        # Module A (16)
        bal_common,
        bal_icsd,
        imb_common,
        imb_icsd,
        oxi_pos_max,
        oxi_neg_min,
        oxi_span,
        oxi_abs_wmean,
        ionicity_max,
        ionicity_wmean,
        dchi_max ** 2,
        n_el,
        s_mix_over_R,
        stoich_l2,
        stoich_l3,
        stoich_l5,
        # Module B (12)
        chi_m_wm,
        chi_m_ws,
        chi_m_rng,
        bg_center,
        eta_wm,
        eta_min,
        eta_max,
        eta_rng,
        an_I1_minus_cat_EA,
        cat_I1_minus_an_EA,
        herzfeld_ratio,
        nonmetal_eneg_share,
        # Module C (16)
        ns_m,
        np_m,
        nd_m,
        nf_m,
        ns_m / val_tot,
        np_m / val_tot,
        nd_m / val_tot,
        nf_m / val_tot,
        us_m,
        up_m,
        ud_m,
        ut_m,
        vec_spd_wm,
        vec_spd_ws,
        dist_vec4,
        dist_vec8,
    ]

    # Module D: Electronegativity-aligned 4 slots: an1 (highest chi), mid1, mid2, cat1 (lowest chi)
    slot_prop_keys = ("Z", "mendeleev", "radius", "eneg", "I1", "EA", "row", "group")
    if len(syms) == 1:
        aligned = [(fracs[0], props[0]), None, None, (fracs[0], props[0])]
    elif len(syms) == 2:
        aligned = [(fracs[0], props[0]), None, None, (fracs[1], props[1])]
    elif len(syms) == 3:
        aligned = [(fracs[0], props[0]), (fracs[1], props[1]), None, (fracs[2], props[2])]
    else:
        aligned = [
            (fracs[0], props[0]),
            (fracs[1], props[1]),
            (fracs[2], props[2]),
            (fracs[-1], props[-1]),
        ]

    for slot in aligned:
        if slot is None:
            feats.extend([0.0] * 9)
        else:
            fr_s, p_s = slot
            feats.append(float(fr_s))
            for k in slot_prop_keys:
                feats.append(p_s[k])

    r_cat_over_an = float(props[-1]["radius"] / max(props[0]["radius"], 1e-6))
    dI1_an_cat = float(props[0]["I1"] - props[-1]["I1"])
    an_to_cat_frac = float(np.log((fracs[0] + 1e-4) / (fracs[-1] + 1e-4)))
    feats.extend([r_cat_over_an, dchi_max, dI1_an_cat, an_to_cat_frac])

    # Module E1: Zero-missing elemental distributions (10 x 4 = 40)
    for prop_name in _STAT_PROPS:
        vals = np.asarray([p[prop_name] for p in props], dtype=np.float64)
        wm = float(np.sum(fracs * vals))
        ws = float(np.sqrt(np.sum(fracs * ((vals - wm) ** 2))))
        rng = float(np.max(vals) - np.min(vals))
        mad = float(np.sum(fracs * np.abs(vals - wm)))
        feats.extend([wm, ws, rng, mad])

    # Module E2: Inorganic chemical families (8)
    f_chal = float(sum(fr for s, fr in zip(syms, fracs) if s in _CHALCOGENS))
    f_ox = float(sum(fr for s, fr in zip(syms, fracs) if s == "O"))
    f_hal = float(sum(fr for s, fr in zip(syms, fracs) if s in _HALOGENS))
    f_pnic = float(sum(fr for s, fr in zip(syms, fracs) if s in _PNICTOGENS))
    f_met = float(sum(fr for s, fr in zip(syms, fracs) if s in _METALLOIDS))
    f_alk = float(sum(fr for s, fr in zip(syms, fracs) if s in _ALKALI_ALKALINE))
    f_tm = float(sum(fr for s, fr in zip(syms, fracs) if s in _TRANSITION_METALS))
    f_re = float(sum(fr for s, fr in zip(syms, fracs) if s in _RARE_EARTH))
    feats.extend([f_chal, f_ox, f_hal, f_pnic, f_met, f_alk, f_tm, f_re])

    # Module F1: Reduced-formula stoichiometry, Zintl/Heusler closed shells & Bloch-Wilson parity (15)
    red_comp, _ = comp.get_reduced_composition_and_factor()
    red_dict = red_comp.get_el_amt_dict()
    n_atoms_fu = float(sum(red_dict.values()))
    is_integer_fu = (
        1.0
        if (n_atoms_fu <= 30.0 and all(abs(v - round(v)) < 1e-3 for v in red_dict.values()))
        else 0.0
    )
    vec_spd_fu = float(
        sum(float(cnt) * _inorganic_element_props(s)["vec_bond"] for s, cnt in red_dict.items())
    )
    vec_sp_fu = float(
        sum(float(cnt) * _inorganic_element_props(s)["vec_sp"] for s, cnt in red_dict.items())
    )
    vec_spd_per_atom = vec_spd_fu / max(n_atoms_fu, 1e-8)

    dist_8_mod = float(min(vec_spd_fu % 8.0, 8.0 - (vec_spd_fu % 8.0)))
    dist_18_mod = float(min(vec_spd_fu % 18.0, 18.0 - (vec_spd_fu % 18.0)))
    dist_24_mod = float(min(vec_spd_fu % 24.0, 24.0 - (vec_spd_fu % 24.0)))
    is_hh_18 = 1.0 if (abs(n_atoms_fu - 3.0) < 0.05 and abs(vec_spd_fu - 18.0) < 0.1) else 0.0
    is_fh_24 = 1.0 if (abs(n_atoms_fu - 4.0) < 0.05 and abs(vec_spd_fu - 24.0) < 0.1) else 0.0

    an_frac = float(np.sum(fracs[enegs >= 1.9]))
    vec_per_anion = (vec_spd_per_atom / an_frac) if an_frac > 0.05 else 0.0
    dist_vec_an_8 = abs(vec_per_anion - 8.0) if an_frac > 0.05 else 8.0

    z_tot_fu = float(
        sum(float(cnt) * _inorganic_element_props(s)["Z"] for s, cnt in red_dict.items())
    )
    z_odd_dist = float(min(z_tot_fu % 2.0, 2.0 - (z_tot_fu % 2.0))) if is_integer_fu > 0.5 else 0.5
    vec_odd_dist = (
        float(min(vec_spd_fu % 2.0, 2.0 - (vec_spd_fu % 2.0))) if is_integer_fu > 0.5 else 0.5
    )
    frac_dev = float(sum(abs(v - round(v)) for v in red_dict.values()) / max(n_atoms_fu, 1e-8))
    is_closed_8_18_24 = (
        1.0
        if (is_integer_fu > 0.5 and (dist_8_mod < 0.05 or dist_18_mod < 0.05 or dist_24_mod < 0.05))
        else 0.0
    )

    feats.extend(
        [
            float(np.log1p(n_atoms_fu)),
            is_integer_fu,
            vec_spd_fu if n_atoms_fu <= 30.0 else 0.0,
            vec_sp_fu if n_atoms_fu <= 30.0 else 0.0,
            dist_8_mod,
            dist_18_mod,
            dist_24_mod,
            is_hh_18,
            is_fh_24,
            vec_per_anion,
            dist_vec_an_8,
            z_odd_dist,
            vec_odd_dist,
            frac_dev,
            is_closed_8_18_24,
        ]
    )

    # Module F2: ICSD oxidation-state preference rank & electronegativity sign alignment (4)
    states_all = [_oxi_states_cached(s)[1] for s in syms]
    common_sets = [set(_oxi_states_cached(s)[0]) for s in syms]
    oxi_combos: List[Tuple[int, ...]] = [()]
    for st in states_all:
        oxi_combos = [cb + (q,) for cb in oxi_combos for q in st]
        if len(oxi_combos) > 2000:
            oxi_combos = oxi_combos[:2000]

    best_rank_cost = 10.0
    n_neutral = 0
    best_common_frac = 0.0
    best_sign_align = 0.0
    for qs in oxi_combos:
        if not (any(q > 0 for q in qs) and any(q < 0 for q in qs)):
            continue
        net = sum(float(fr) * q for fr, q in zip(fracs, qs))
        if abs(net) < 1e-4:
            n_neutral += 1
            rank_cost = sum(
                float(fr) * states_all[idx].index(q)
                for idx, (fr, q) in enumerate(zip(fracs, qs))
            )
            common_frac = sum(
                float(fr)
                for idx, (fr, q) in enumerate(zip(fracs, qs))
                if q in common_sets[idx]
            )
            pos_enegs = [enegs[i] for i, q in enumerate(qs) if q > 0]
            neg_enegs = [enegs[i] for i, q in enumerate(qs) if q < 0]
            sign_ok = 1.0 if (max(pos_enegs) < min(neg_enegs) + 0.15) else 0.0
            total_cost = rank_cost + (1.0 - sign_ok) * 3.0
            if total_cost < best_rank_cost:
                best_rank_cost = total_cost
                best_common_frac = common_frac
                best_sign_align = sign_ok

    feats.extend(
        [
            float(best_rank_cost),
            float(best_common_frac),
            float(best_sign_align),
            float(np.log1p(n_neutral)),
        ]
    )

    # Module F3: NIST 1997 atomic ground-state HOMO/LUMO orbital band edges (6)
    try:
        int_formula, _ = comp.get_integer_formula_and_factor()
        ao_vals = _nist_ao_band_edges(int_formula)
    except Exception:
        ao_vals = (-1.0, 0.0, -1.0, 0.0, 0.0, 0.0)
    feats.extend(ao_vals)

    out = np.asarray(feats, dtype=np.float64)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class InorganicElectronicFeaturizer:
    """Train-only fitted inorganic electronic-structure physics featurizer (157 descriptors).

    Parameters
    ----------
    include_fractions : bool, default=True
        Include train-vocabulary atomic fractions (and optionally mass fractions).
    include_wt : bool, default=True
        Include mass elemental fractions alongside atomic fractions.
    include_descriptors : bool, default=True
        Include all 157 analytical inorganic electronic descriptors.
    drop_zero_var : bool, default=True
        Drop columns with zero variance on the training fold.
    """

    def __init__(
        self,
        *,
        include_fractions: bool = True,
        include_wt: bool = True,
        include_descriptors: bool = True,
        drop_zero_var: bool = True,
    ) -> None:
        if not include_fractions and not include_descriptors:
            raise ValueError("At least one of include_fractions or include_descriptors must be True.")
        self.include_fractions = bool(include_fractions)
        self.include_wt = bool(include_wt)
        self.include_descriptors = bool(include_descriptors)
        self.drop_zero_var = bool(drop_zero_var)
        self.elements_: List[str] = []
        self.feature_names_: List[str] = []
        self._keep_cols_: Optional[List[str]] = None

    @staticmethod
    def _parse_compositions(formulas: Sequence[str | Composition]) -> List[Composition]:
        return [f if isinstance(f, Composition) else Composition(str(f)) for f in formulas]

    def _build_frame(self, comps: List[Composition]) -> pd.DataFrame:
        n = len(comps)
        n_el = len(self.elements_)
        el_idx = {s: i for i, s in enumerate(self.elements_)}

        at_mat = np.zeros((n, n_el), dtype=np.float32) if self.include_fractions else None
        wt_mat = (
            np.zeros((n, n_el), dtype=np.float32)
            if (self.include_fractions and self.include_wt)
            else None
        )
        n_desc = len(ELECTRONIC_FEATURE_NAMES)
        desc_mat = np.zeros((n, n_desc), dtype=np.float32) if self.include_descriptors else None

        for row_i, comp in enumerate(comps):
            fdict = comp.fractional_composition.get_el_amt_dict()
            if at_mat is not None:
                for sym, fr in fdict.items():
                    j = el_idx.get(sym)
                    if j is not None:
                        at_mat[row_i, j] = float(fr)
            if wt_mat is not None:
                for sym in fdict:
                    j = el_idx.get(sym)
                    if j is not None:
                        wt_mat[row_i, j] = float(comp.get_wt_fraction(Element(sym)))
            if desc_mat is not None:
                desc_mat[row_i] = compute_electronic_descriptors(comp).astype(np.float32)

        blocks: List[np.ndarray] = []
        cols: List[str] = []
        if at_mat is not None:
            blocks.append(at_mat)
            cols.extend(f"el_at_{s}" for s in self.elements_)
        if wt_mat is not None:
            blocks.append(wt_mat)
            cols.extend(f"el_wt_{s}" for s in self.elements_)
        if desc_mat is not None:
            blocks.append(desc_mat)
            cols.extend(ELECTRONIC_FEATURE_NAMES)

        arr = np.concatenate(blocks, axis=1)
        return pd.DataFrame(arr, columns=cols)

    def fit(self, formulas: Sequence[str | Composition]) -> "InorganicElectronicFeaturizer":
        comps = self._parse_compositions(formulas)
        self.elements_ = sorted({el.symbol for c in comps for el in c.elements})
        df = self._build_frame(comps)
        if self.drop_zero_var:
            std = df.std(axis=0, ddof=0)
            self._keep_cols_ = [c for c in df.columns if float(std[c]) > 1e-12]
        else:
            self._keep_cols_ = list(df.columns)
        self.feature_names_ = list(self._keep_cols_)
        return self

    def transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        if self._keep_cols_ is None:
            raise RuntimeError("InorganicElectronicFeaturizer must be fitted before calling transform().")
        comps = self._parse_compositions(formulas)
        df = self._build_frame(comps)
        return df[self._keep_cols_].copy()

    def fit_transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        comps = self._parse_compositions(formulas)
        self.elements_ = sorted({el.symbol for c in comps for el in c.elements})
        df = self._build_frame(comps)
        if self.drop_zero_var:
            std = df.std(axis=0, ddof=0)
            self._keep_cols_ = [c for c in df.columns if float(std[c]) > 1e-12]
        else:
            self._keep_cols_ = list(df.columns)
        self.feature_names_ = list(self._keep_cols_)
        return df[self._keep_cols_].copy()
