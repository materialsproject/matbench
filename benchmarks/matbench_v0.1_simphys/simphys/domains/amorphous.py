"""Analytical amorphous / bulk metallic glass (BMG) physics featurizer.

Encodes composition-only physical descriptors grounded in classical glass-forming
ability (GFA) theory—zero external DFT data and zero missing values across
metallic, rare-earth, and metalloid glass-forming systems:

1. Inoue's empirical rules, Takeuchi & Inoue (2005) binary liquid mixing enthalpies,
   and Egami-Waseda topological instability criteria (20 dims).
2. Ordered ternary compositional & pairwise physical tensor (Top-1/2/3 slots +
   pairwise DeltaH_mix, atomic radius ratios R*, and electronegativity gaps; 39 dims).
3. Zero-missing elemental property distributions, s/p/d/f valence shell statistics,
   deep-eutectic proxies, and chemical-family interaction terms (58 dims).
4. Optional train-only atomic and weight elemental fractions (`el_at_*`, `el_wt_*`).

References:
    - A. Inoue, Acta Materialia 48(1), 279-306 (2000).
    - A. Takeuchi & A. Inoue, Mater. Trans. 46(12), 2817-2829 (2005).
    - T. Egami & Y. Waseda, J. Non-Cryst. Solids 64(1-2), 113-134 (1984).
    - D. B. Miracle, Nature Materials 3, 697-702 (2004).
    - L. Ward et al., npj Computational Materials 2, 16028 (2016).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

from ._miedema_ti2005 import get_mixing_enthalpy

_METALLOIDS = frozenset({"B", "C", "Si", "P", "Ge", "As", "Sb", "Te"})
_ETM_RE = frozenset(
    {
        "Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
        "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Ti", "Zr", "Hf",
        "V", "Nb", "Ta", "Cr", "Mo", "W", "Th", "Pa", "U",
    }
)
_LTM = frozenset(
    {"Mn", "Fe", "Co", "Ni", "Cu", "Tc", "Ru", "Rh", "Pd", "Ag", "Re", "Os", "Ir", "Pt", "Au"}
)
_SIMPLE_METALS = frozenset(
    {
        "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Zn", "Ga", "Rb",
        "Sr", "Cd", "In", "Sn", "Cs", "Ba", "Hg", "Tl", "Pb", "Bi",
    }
)

# 8 zero-missing elemental properties across metallic/metalloid periodic table
_STAT_PROP_NAMES: Tuple[str, ...] = (
    "mendeleev",
    "radius",
    "eneg",
    "tm_k",
    "vm",
    "row",
    "group",
    "mass",
)


@lru_cache(maxsize=256)
def _element_props(symbol: str) -> Dict[str, float]:
    """Return finite physical properties for an element with safe analytical fallbacks."""
    e = Element(symbol)
    nr = int(e.row)
    es = e.full_electronic_structure

    ns = float(sum(c for n, o, c in es if o == "s" and n == nr))
    np_ = float(sum(c for n, o, c in es if o == "p" and n == nr))
    nd = float(sum(c for n, o, c in es if o == "d" and n == nr - 1))
    nf = float(sum(c for n, o, c in es if o == "f" and n == nr - 2))

    # Classical metallic VEC (s + p + d outside noble-gas / filled-f core)
    vec_spd = ns + np_ + nd
    unfilled_s = (2.0 - ns) if (0.0 < ns < 2.0) else 0.0
    unfilled_p = (6.0 - np_) if (0.0 < np_ < 6.0) else 0.0
    unfilled_d = (10.0 - nd) if (0.0 < nd < 10.0) else 0.0
    unfilled_f = (14.0 - nf) if (0.0 < nf < 14.0) else 0.0

    # Safe finite extraction for rare edge elements (e.g., noble gases)
    r = e.atomic_radius
    if r is None or not np.isfinite(float(r)):
        r = e.atomic_radius_calculated or 1.40
    eneg = e.X
    if eneg is None or not np.isfinite(float(eneg)):
        eneg = 1.80
    tm = e.melting_point
    if tm is None or not np.isfinite(float(tm)):
        tm = 1200.0
    vm = e.molar_volume
    if vm is None or not np.isfinite(float(vm)):
        vm = 10.0
    mend = e.mendeleev_no
    if mend is None or not np.isfinite(float(mend)):
        mend = float(e.Z)

    return {
        "Z": float(e.Z),
        "mendeleev": float(mend),
        "radius": float(r),
        "eneg": float(eneg),
        "tm_k": float(tm),
        "vm": float(vm),
        "row": float(nr),
        "group": float(e.group),
        "mass": float(e.atomic_mass),
        "ns": ns,
        "np": np_,
        "nd": nd,
        "nf": nf,
        "vec_spd": vec_spd,
        "unfilled_p": unfilled_p,
        "unfilled_d": unfilled_d,
        "unfilled_tot": unfilled_s + unfilled_p + unfilled_d + unfilled_f,
    }


def _build_feature_names() -> List[str]:
    names: List[str] = [
        # Module A: Inoue rules, Miedema thermodynamics & Egami instability (20 dims)
        "am_n_elements",
        "am_s_mix_over_R",
        "am_frac_max",
        "am_frac_min",
        "am_frac_hhi",
        "am_delta_r",
        "am_r_ratio_max_min",
        "am_r_diff_max_min",
        "am_delta_v",
        "am_egami_lambda0",
        "am_egami_lambda_v",
        "am_dh_mix_kj",
        "am_dh_mix_abs_kj",
        "am_dh_pair_min_kj",
        "am_dh_pair_max_kj",
        "am_dh_pair_span_kj",
        "am_dh_pair_wstd_kj",
        "am_dh_neg_pair_weight",
        "am_log_omega",
        "am_miedema_cov",
    ]

    # Module B: Ordered ternary slot & pairwise physical tensor (39 dims)
    slot_keys = ("frac", "Z", "mendeleev", "radius", "eneg", "tm_k", "vm", "vec_spd", "nd", "np")
    for k in (1, 2, 3):
        for key in slot_keys:
            names.append(f"am_s{k}_{key}")
    for a, b in ((1, 2), (1, 3), (2, 3)):
        names.extend([f"am_p{a}{b}_dh_kj", f"am_p{a}{b}_r_ratio", f"am_p{a}{b}_eneg_diff"])

    # Module C1: Elemental property distributions across 8 zero-missing properties (40 dims)
    for prop in _STAT_PROP_NAMES:
        for stat in ("wmean", "wstd", "min", "max", "range"):
            names.append(f"am_{prop}_{stat}")

    # Module C2: Valence electron shell & orbital descriptors (10 dims)
    names.extend(
        [
            "am_ns_mean",
            "am_np_mean",
            "am_nd_mean",
            "am_nf_mean",
            "am_vec_spd_mean",
            "am_vec_spd_std",
            "am_unfilled_p_mean",
            "am_unfilled_d_mean",
            "am_unfilled_tot_mean",
            "am_d_frac_of_val",
        ]
    )

    # Module C3: Deep-eutectic & glass chemical-family interaction proxies (8 dims)
    names.extend(
        [
            "am_tm_min_over_mean",
            "am_frac_metalloid",
            "am_frac_etm_re",
            "am_frac_ltm",
            "am_frac_simple_metal",
            "am_etm_ltm_prod",
            "am_tm_metalloid_prod",
            "am_near_tm80m20",
        ]
    )
    return names


AMORPHOUS_FEATURE_NAMES: List[str] = _build_feature_names()


def compute_amorphous_descriptors(comp: Composition) -> np.ndarray:
    """Compute 117 analytical amorphous/BMG physics descriptors from a pymatgen Composition."""
    fdict = comp.fractional_composition.get_el_amt_dict()
    items = [(sym, float(fr)) for sym, fr in fdict.items() if fr > 1e-12]
    if not items:
        return np.zeros(len(AMORPHOUS_FEATURE_NAMES), dtype=np.float64)

    # Sort descending by atomic fraction, tie-break by atomic number Z for determinism
    items.sort(key=lambda kv: (kv[1], _element_props(kv[0])["Z"]), reverse=True)
    syms = [kv[0] for kv in items]
    fracs = np.asarray([kv[1] for kv in items], dtype=np.float64)
    fracs = fracs / float(np.sum(fracs))
    props = [_element_props(s) for s in syms]

    n_el = float(len(syms))
    s_mix_over_R = float(-np.sum(fracs * np.log(np.clip(fracs, 1e-15, 1.0))))
    frac_max = float(fracs[0])
    frac_min = float(fracs[-1])
    frac_hhi = float(np.sum(fracs * fracs))

    radii = np.asarray([p["radius"] for p in props], dtype=np.float64)
    vms = np.asarray([p["vm"] for p in props], dtype=np.float64)
    tms = np.asarray([p["tm_k"] for p in props], dtype=np.float64)

    r_bar = float(np.sum(fracs * radii))
    v_bar = float(np.sum(fracs * vms))
    tm_bar = float(np.sum(fracs * tms))

    delta_r = float(np.sqrt(np.sum(fracs * ((1.0 - radii / max(r_bar, 1e-8)) ** 2))))
    r_max = float(np.max(radii))
    r_min = float(np.min(radii))
    r_ratio_max_min = r_max / max(r_min, 1e-8)
    r_diff_max_min = r_max - r_min
    delta_v = float(np.sqrt(np.sum(fracs * ((1.0 - vms / max(v_bar, 1e-8)) ** 2))))

    # Egami-Waseda topological instability relative to host element (slot 0)
    r_host = radii[0]
    v_host = vms[0]
    if len(syms) > 1:
        egami_lambda0 = float(np.sum(fracs[1:] * np.abs((radii[1:] / max(r_host, 1e-8)) ** 3 - 1.0)))
        egami_lambda_v = float(np.sum(fracs[1:] * np.abs(vms[1:] / max(v_host, 1e-8) - 1.0)))
    else:
        egami_lambda0 = 0.0
        egami_lambda_v = 0.0

    # Takeuchi & Inoue (2005) binary liquid mixing enthalpy aggregation
    dh_mix = 0.0
    tot_pair_w = 0.0
    cov_pair_w = 0.0
    neg_pair_w = 0.0
    pair_dhs: List[float] = []
    pair_ws: List[float] = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            w = 4.0 * float(fracs[i] * fracs[j])
            tot_pair_w += w
            dh_ij = get_mixing_enthalpy(syms[i], syms[j])
            if dh_ij is not None:
                cov_pair_w += w
                dh_mix += w * dh_ij
                pair_dhs.append(dh_ij)
                pair_ws.append(w)
                if dh_ij < 0.0:
                    neg_pair_w += w

    if pair_dhs:
        dh_arr = np.asarray(pair_dhs, dtype=np.float64)
        pw_arr = np.asarray(pair_ws, dtype=np.float64)
        pw_norm = pw_arr / max(float(np.sum(pw_arr)), 1e-12)
        dh_mean_pw = float(np.sum(pw_norm * dh_arr))
        dh_wstd = float(np.sqrt(np.sum(pw_norm * ((dh_arr - dh_mean_pw) ** 2))))
        dh_min = float(np.min(dh_arr))
        dh_max = float(np.max(dh_arr))
        dh_span = dh_max - dh_min
    else:
        dh_wstd = 0.0
        dh_min = 0.0
        dh_max = 0.0
        dh_span = 0.0

    miedema_cov = (cov_pair_w / tot_pair_w) if tot_pair_w > 1e-12 else 1.0
    neg_pair_share = (neg_pair_w / cov_pair_w) if cov_pair_w > 1e-12 else 0.0
    # Yang-Zhang Omega (in consistent kJ/mol units: R = 8.31446e-3 kJ/(mol*K))
    s_mix_kj_per_K = s_mix_over_R * 8.314462618e-3
    omega = (tm_bar * s_mix_kj_per_K) / (abs(dh_mix) + 1.0)
    log_omega = float(np.log1p(max(omega, 0.0)))

    feats: List[float] = [
        n_el,
        s_mix_over_R,
        frac_max,
        frac_min,
        frac_hhi,
        delta_r,
        r_ratio_max_min,
        r_diff_max_min,
        delta_v,
        egami_lambda0,
        egami_lambda_v,
        dh_mix,
        abs(dh_mix),
        dh_min,
        dh_max,
        dh_span,
        dh_wstd,
        neg_pair_share,
        log_omega,
        miedema_cov,
    ]

    # Module B: Ordered ternary slot tensor (Top-1, Top-2, Top-3)
    slot_prop_keys = ("Z", "mendeleev", "radius", "eneg", "tm_k", "vm", "vec_spd", "nd", "np")
    for k in range(3):
        if k < len(syms):
            feats.append(float(fracs[k]))
            pk = props[k]
            for key in slot_prop_keys:
                feats.append(pk[key])
        else:
            feats.extend([0.0] * 10)

    # Ordered pairwise interactions (1,2), (1,3), (2,3)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if a < len(syms) and b < len(syms):
            dh_ab = get_mixing_enthalpy(syms[a], syms[b])
            dh_val = float(dh_ab) if dh_ab is not None else 0.0
            ra, rb = props[a]["radius"], props[b]["radius"]
            r_star = min(ra, rb) / max(ra, rb, 1e-8)
            eneg_diff = abs(props[a]["eneg"] - props[b]["eneg"])
            feats.extend([dh_val, r_star, eneg_diff])
        else:
            feats.extend([0.0, 0.0, 0.0])

    # Module C1: Elemental property distributions (8 x 5 = 40 dims)
    for prop_name in _STAT_PROP_NAMES:
        vals = np.asarray([p[prop_name] for p in props], dtype=np.float64)
        wmean = float(np.sum(fracs * vals))
        wstd = float(np.sqrt(np.sum(fracs * ((vals - wmean) ** 2))))
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        feats.extend([wmean, wstd, vmin, vmax, vmax - vmin])

    # Module C2: Valence shell statistics (10 dims)
    ns_arr = np.asarray([p["ns"] for p in props], dtype=np.float64)
    np_arr = np.asarray([p["np"] for p in props], dtype=np.float64)
    nd_arr = np.asarray([p["nd"] for p in props], dtype=np.float64)
    nf_arr = np.asarray([p["nf"] for p in props], dtype=np.float64)
    vec_arr = np.asarray([p["vec_spd"] for p in props], dtype=np.float64)
    up_arr = np.asarray([p["unfilled_p"] for p in props], dtype=np.float64)
    ud_arr = np.asarray([p["unfilled_d"] for p in props], dtype=np.float64)
    ut_arr = np.asarray([p["unfilled_tot"] for p in props], dtype=np.float64)

    ns_m = float(np.sum(fracs * ns_arr))
    np_m = float(np.sum(fracs * np_arr))
    nd_m = float(np.sum(fracs * nd_arr))
    nf_m = float(np.sum(fracs * nf_arr))
    vec_m = float(np.sum(fracs * vec_arr))
    vec_s = float(np.sqrt(np.sum(fracs * ((vec_arr - vec_m) ** 2))))
    up_m = float(np.sum(fracs * up_arr))
    ud_m = float(np.sum(fracs * ud_arr))
    ut_m = float(np.sum(fracs * ut_arr))
    d_frac = nd_m / max(ns_m + np_m + nd_m + nf_m, 1e-8)
    feats.extend([ns_m, np_m, nd_m, nf_m, vec_m, vec_s, up_m, ud_m, ut_m, d_frac])

    # Module C3: Deep-eutectic & chemical-family proxies (8 dims)
    tm_min_over_mean = float(np.min(tms)) / max(tm_bar, 1e-8)
    frac_met = float(sum(fr for s, fr in zip(syms, fracs) if s in _METALLOIDS))
    frac_etm_re = float(sum(fr for s, fr in zip(syms, fracs) if s in _ETM_RE))
    frac_ltm = float(sum(fr for s, fr in zip(syms, fracs) if s in _LTM))
    frac_simple = float(sum(fr for s, fr in zip(syms, fracs) if s in _SIMPLE_METALS))
    etm_ltm_prod = frac_etm_re * frac_ltm
    tm_met_prod = (frac_etm_re + frac_ltm) * frac_met
    near_tm80m20 = float(np.exp(-(((frac_met - 0.20) / 0.08) ** 2)))

    feats.extend(
        [
            tm_min_over_mean,
            frac_met,
            frac_etm_re,
            frac_ltm,
            frac_simple,
            etm_ltm_prod,
            tm_met_prod,
            near_tm80m20,
        ]
    )

    out = np.asarray(feats, dtype=np.float64)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class AmorphousFeaturizer:
    """Train-only fitted amorphous/BMG physics featurizer.

    Matches the leakage-free contract of ``MetallurgyFeaturizer``: elemental
    vocabularies and zero-variance column masks are fitted strictly on training
    compositions, while the 117 analytical descriptors are computed purely from
    nominal formulas.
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
        desc_mat = (
            np.zeros((n, len(AMORPHOUS_FEATURE_NAMES)), dtype=np.float32)
            if self.include_descriptors
            else None
        )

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
                desc_mat[row_i] = compute_amorphous_descriptors(comp).astype(np.float32)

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
            cols.extend(AMORPHOUS_FEATURE_NAMES)

        arr = np.concatenate(blocks, axis=1)
        return pd.DataFrame(arr, columns=cols)

    def fit(self, formulas: Sequence[str | Composition]) -> "AmorphousFeaturizer":
        comps = self._parse_compositions(formulas)
        vocab = sorted({el.symbol for c in comps for el in c.elements})
        self.elements_ = vocab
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
            raise RuntimeError("AmorphousFeaturizer must be fitted before calling transform().")
        comps = self._parse_compositions(formulas)
        df = self._build_frame(comps)
        return df[self._keep_cols_].copy()

    def fit_transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        comps = self._parse_compositions(formulas)
        vocab = sorted({el.symbol for c in comps for el in c.elements})
        self.elements_ = vocab
        df = self._build_frame(comps)
        if self.drop_zero_var:
            std = df.std(axis=0, ddof=0)
            self._keep_cols_ = [c for c in df.columns if float(std[c]) > 1e-12]
        else:
            self._keep_cols_ = list(df.columns)
        self.feature_names_ = list(self._keep_cols_)
        return df[self._keep_cols_].copy()
