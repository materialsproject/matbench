"""Band-gap feature definitions recovered from Rudra Tiwari's Kaggle exptgap-v2 notebook."""
import logging
import os
import urllib.request

import numpy as np
from gensim.models import Word2Vec
from matminer.featurizers.composition import ElementProperty
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

log = logging.getLogger(__name__)


_ORBITAL_ENERGIES = {
    'H':  {'1s': -13.6},
    'He': {'1s': -24.6},
    'Li': {'2s': -5.4},
    'Be': {'2s': -9.3},
    'B':  {'2s': -14.0, '2p': -8.3},
    'C':  {'2s': -19.4, '2p': -11.3},
    'N':  {'2s': -25.6, '2p': -14.5},
    'O':  {'2s': -32.4, '2p': -13.6},
    'F':  {'2s': -40.2, '2p': -17.4},
    'Ne': {'2s': -48.5, '2p': -21.6},
    'Na': {'3s': -5.1},
    'Mg': {'3s': -7.6},
    'Al': {'3s': -11.3, '3p': -6.0},
    'Si': {'3s': -15.0, '3p': -8.2},
    'P':  {'3s': -18.7, '3p': -10.5},
    'S':  {'3s': -22.7, '3p': -10.4},
    'Cl': {'3s': -25.3, '3p': -13.0},
    'Ar': {'3s': -29.2, '3p': -15.8},
    'K':  {'4s': -4.3},
    'Ca': {'4s': -6.1},
    'Sc': {'4s': -6.6, '3d': -8.0},
    'Ti': {'4s': -6.8, '3d': -8.5},
    'V':  {'4s': -6.7, '3d': -8.3},
    'Cr': {'4s': -6.8, '3d': -8.7},
    'Mn': {'4s': -7.4, '3d': -9.5},
    'Fe': {'4s': -7.9, '3d': -10.0},
    'Co': {'4s': -7.9, '3d': -10.0},
    'Ni': {'4s': -7.6, '3d': -10.0},
    'Cu': {'4s': -7.7, '3d': -11.7},
    'Zn': {'4s': -9.4, '3d': -17.3},
    'Ga': {'4s': -12.6, '4p': -6.0},
    'Ge': {'4s': -15.6, '4p': -7.9},
    'As': {'4s': -18.6, '4p': -9.8},
    'Se': {'4s': -21.1, '4p': -9.8},
    'Br': {'4s': -24.0, '4p': -11.8},
    'Kr': {'4s': -27.5, '4p': -14.0},
    'Rb': {'5s': -4.2},
    'Sr': {'5s': -5.7},
    'Y':  {'5s': -6.5, '4d': -7.4},
    'Zr': {'5s': -6.8, '4d': -8.3},
    'Nb': {'5s': -6.9, '4d': -8.5},
    'Mo': {'5s': -7.1, '4d': -8.9},
    'Ru': {'5s': -7.4, '4d': -8.7},
    'Rh': {'5s': -7.5, '4d': -8.8},
    'Pd': {'4d': -8.3},
    'Ag': {'5s': -7.6, '4d': -12.3},
    'Cd': {'5s': -9.0, '4d': -16.7},
    'In': {'5s': -12.0, '5p': -5.8},
    'Sn': {'5s': -14.6, '5p': -7.3},
    'Sb': {'5s': -16.5, '5p': -8.6},
    'Te': {'5s': -19.0, '5p': -9.0},
    'I':  {'5s': -21.1, '5p': -10.5},
    'Xe': {'5s': -23.4, '5p': -12.1},
    'Cs': {'6s': -3.9},
    'Ba': {'6s': -5.2},
    'La': {'6s': -5.6, '5d': -7.5},
    'Ce': {'6s': -5.5, '5d': -7.3, '4f': -7.0},
    'Hf': {'6s': -7.0, '5d': -8.1},
    'Ta': {'6s': -7.9, '5d': -9.6},
    'W':  {'6s': -8.0, '5d': -9.8},
    'Re': {'6s': -7.9, '5d': -9.2},
    'Os': {'6s': -8.4, '5d': -10.0},
    'Ir': {'6s': -9.1, '5d': -10.7},
    'Pt': {'6s': -9.0, '5d': -10.5},
    'Au': {'6s': -9.2, '5d': -12.8},
    'Pb': {'6s': -15.0, '6p': -7.4},
    'Bi': {'6s': -16.7, '6p': -7.3},
}


def _compute_homo_lumo_gap(comp):
    """Compute HOMO-LUMO gap estimate from atomic orbital energies.

    For each element, find the highest occupied orbital energy.
    HOMO = max of all elements' highest occupied energies (weighted)
    LUMO = next available orbital above HOMO
    Gap  = LUMO - HOMO (eV)

    Returns [homo_energy, lumo_energy, gap] or [0, 0, 0] if unknown.
    """
    elements = comp.get_el_amt_dict()
    highest_occ = []
    all_energies = []

    for el, frac in elements.items():
        if el not in _ORBITAL_ENERGIES:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        orbs = _ORBITAL_ENERGIES[el]
        # Highest occupied = least negative energy
        max_e = max(orbs.values())
        highest_occ.append((max_e, frac))
        for e in orbs.values():
            all_energies.append(e)

    if not highest_occ:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Composition-weighted HOMO
    homo = sum(e * f for e, f in highest_occ) / sum(f for _, f in highest_occ)

    # LUMO estimate: find the lowest energy level above HOMO
    above = [e for e in all_energies if e > homo]
    if above:
        lumo = min(above)
    else:
        # No unoccupied level found — use offset
        lumo = homo + 1.0

    gap = lumo - homo
    return np.array([homo, lumo, gap], dtype=np.float32)


class BandGapFeaturizer:
    """V2 featurizer: Magpie (132) + Band-gap extras + Mat2Vec (200d).

    Each extra featurizer is computed independently. String-valued
    features (AtomicOrbitals) replaced with manual numeric computation.
    OxidationStates/ElectronegativityDiff use pre-assigned oxi states.
    """
    GCS = "https://storage.googleapis.com/mat2vec/"
    FILES = ["pretrained_embeddings",
             "pretrained_embeddings.wv.vectors.npy",
             "pretrained_embeddings.trainables.syn1neg.npy"]

    def __init__(self, cache="mat2vec_cache"):
        from matminer.featurizers.composition import (
            Stoichiometry, ValenceOrbital, IonProperty, BandCenter
        )
        from matminer.featurizers.composition.element import TMetalFraction

        self.ep_magpie = ElementProperty.from_preset("magpie")
        self.n_mg = len(self.ep_magpie.feature_labels())

        # ── Extra featurizers ─────────────────────────────────────────
        # NOTE: OxidationStates & ElectronegativityDiff REMOVED.
        #   add_charges_from_oxi_state_guesses() hangs for minutes per
        #   composition on complex materials. IonProperty already gives
        #   oxidation state info. Magpie has electronegativity stats.
        self.extra_featurizers = [
            ("Stoichiometry",  Stoichiometry()),
            ("ValenceOrbital", ValenceOrbital()),
            ("IonProperty",    IonProperty()),
            ("BandCenter",     BandCenter()),
            ("TMetalFraction", TMetalFraction()),
        ]

        # Manual: HOMO/LUMO gap (3 features) — replaces AtomicOrbitals
        self._manual_feat_names = ["HOMO_energy", "LUMO_energy", "HOMO_LUMO_gap"]

        # Pre-detect sizes
        self._extra_sizes = {}
        for name, ftzr in self.extra_featurizers:
            try:
                self._extra_sizes[name] = len(ftzr.feature_labels())
            except:
                self._extra_sizes[name] = None

        self.n_extra = None
        self.scaler = None

        os.makedirs(cache, exist_ok=True)
        for f in self.FILES:
            p = os.path.join(cache, f)
            if not os.path.exists(p):
                log.info(f"  Downloading {f}...")
                urllib.request.urlretrieve(self.GCS + f, p)
        self.m2v = Word2Vec.load(os.path.join(cache, "pretrained_embeddings"))
        self.emb = {w: self.m2v.wv[w] for w in self.m2v.wv.index_to_key}

    def _pool(self, c):
        v, t = np.zeros(200, np.float32), 0.0
        for s, f in c.get_el_amt_dict().items():
            if s in self.emb: v += f * self.emb[s]; t += f
        return v / max(t, 1e-8)

    def _featurize_extra(self, comp):
        """Featurize one composition with all extra featurizers."""
        parts = []

        for name, ftzr in self.extra_featurizers:
            try:
                vals = np.array(ftzr.featurize(comp), np.float32)
                parts.append(np.nan_to_num(vals, nan=0.0))
                if self._extra_sizes.get(name) is None:
                    self._extra_sizes[name] = len(vals)
            except:
                sz = self._extra_sizes.get(name, 0) or 1
                parts.append(np.zeros(sz, np.float32))

        # Manual HOMO/LUMO gap (replaces AtomicOrbitals)
        parts.append(_compute_homo_lumo_gap(comp))

        return np.concatenate(parts)

    def featurize_all(self, comps):
        out = []
        n_fail_mg = 0
        oxi_success, oxi_total = 0, 0

        # Detect feature sizes on first composition
        test_ex = self._featurize_extra(comps[0])
        self.n_extra = len(test_ex)

        total = self.n_mg + self.n_extra + 200
        log.info(f"V2 Features: {self.n_mg} Magpie + "
                 f"{self.n_extra} Extra + 200 Mat2Vec = {total}d total")
        log.info("Extra layout:")
        for name, _ in self.extra_featurizers:
            log.info(f"  {name:25s}: {self._extra_sizes.get(name, '?')}")
        log.info(f"  {'HOMO/LUMO gap':25s}: 3 (manual)")

        for c in tqdm(comps, desc="  Featurizing (V2)", leave=False):
            try:
                mg = np.array(self.ep_magpie.featurize(c), np.float32)
            except:
                mg = np.zeros(self.n_mg, np.float32)
                n_fail_mg += 1

            ex = self._featurize_extra(c)

            out.append(np.concatenate([
                np.nan_to_num(mg, nan=0.0),
                np.nan_to_num(ex, nan=0.0),
                self._pool(c)
            ]))

        if n_fail_mg > 0:
            log.warning(f"Magpie failed on {n_fail_mg} compositions")

        X = np.array(out)
        log.info(f"Feature matrix: {X.shape}")
        return X

    def fit_scaler(self, X): self.scaler = StandardScaler().fit(X)
    def transform(self, X):
        if not self.scaler: return X
        return np.nan_to_num(self.scaler.transform(X), nan=0.0).astype(np.float32)

    def feature_report(self, X):
        """Print diagnostic report on feature quality."""
        print(f"\n  {'='*60}")
        print(f"  FEATURE DIAGNOSTIC REPORT — V2 BandGapFeaturizer")
        print(f"  {'='*60}")
        print(f"  Total features:  {X.shape[1]}")
        print(f"  Total samples:   {X.shape[0]}")
        print(f"  Magpie:          {self.n_mg}")
        print(f"  Extra:           {self.n_extra}")
        print(f"  Mat2Vec:         200")

        # Per-featurizer report
        print(f"\n  Extra featurizer breakdown:")
        offset = self.n_mg
        all_names_sizes = (
            [(n, self._extra_sizes.get(n, 0)) for n, _ in self.extra_featurizers] +
            [("HOMO/LUMO gap", 3)]
        )
        for name, sz in all_names_sizes:
            if sz and sz > 0:
                chunk = X[:, offset:offset+sz]
                v = np.var(chunk, axis=0)
                zv = (v < 1e-10).sum()
                sp = ((chunk == 0).mean(axis=0) > 0.95).sum()
                nz = (chunk != 0).any(axis=0).sum()  # features with any nonzero
                print(f"    {name:25s}: {sz:3d} feats, "
                      f"active={nz}/{sz}, zerovar={zv}, >95%sparse={sp}")
                offset += sz

        var = np.var(X, axis=0)
        zero_var = np.where(var < 1e-10)[0]
        sparsity = (X == 0).mean(axis=0)
        very_sparse = np.where(sparsity > 0.95)[0]

        print(f"\n  {'✓' if len(zero_var) == 0 else '⚠'} "
              f"{len(zero_var)} zero-variance features total")
        print(f"  {'✓' if len(very_sparse) == 0 else '⚠'} "
              f"{len(very_sparse)} features with >95% zeros")

        print(f"\n  Per-group summary:")
        groups = [
            ("Magpie", 0, self.n_mg),
            ("Extra", self.n_mg, self.n_mg + self.n_extra),
            ("Mat2Vec", self.n_mg + self.n_extra, X.shape[1]),
        ]
        for name, start, end in groups:
            g_var = var[start:end]
            g_zv = (g_var < 1e-10).sum()
            print(f"    {name:12s}: {end-start:3d} feats, zerovar={g_zv}, "
                  f"var=[{g_var.min():.2e}, {g_var.max():.2e}]")
        print(f"  {'='*60}\n")
