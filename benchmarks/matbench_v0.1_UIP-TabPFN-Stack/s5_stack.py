"""
Step 5 (second pipeline): target-transformed multi-view TabPFN v2 + full-rank multi-kernel models
+ strictly nested out-of-fold L1 stacking for 2D exfoliation energy (MAE).

Reads fold{k}/train.parquet and fold{k}/test_X.parquet from DATA_DIR (written by s5_folds.py) and writes
fold{k}.csv (id, pred) to OUT_DIR. Every choice (target transform, model subset, stacking weights) is made
by inner 5-fold CV on the outer training split only.

    OMP_NUM_THREADS=3 python s5_stack.py [DATA_DIR] [OUT_DIR]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "3")

import gc
import math
import subprocess
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import euclidean_distances, manhattan_distances
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

warnings.filterwarnings("ignore", category=ConvergenceWarning)

torch.set_num_threads(3)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

import sys
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "folds"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "pred_stack"
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
BASE_SEED = 42


def pick_device(max_used_mb=6144):
    if not torch.cuda.is_available():
        return "cpu", "torch.cuda.is_available() is False"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
        if not vals:
            return "cpu", f"could not parse nvidia-smi output: {out!r}"
        used_mb = vals[0]
        if used_mb < max_used_mb:
            return "cuda", f"nvidia-smi memory.used={used_mb} MiB (< {max_used_mb} MiB)"
        return "cpu", f"nvidia-smi memory.used={used_mb} MiB (>= {max_used_mb} MiB)"
    except Exception as exc:
        return "cpu", f"nvidia-smi failed ({exc}); using cpu"


def load_fold(fold_idx):
    tr_path = os.path.join(DATA_DIR, f"fold{fold_idx}", "train.parquet")
    te_path = os.path.join(DATA_DIR, f"fold{fold_idx}", "test_X.parquet")
    tr_df = pd.read_parquet(tr_path)
    te_df = pd.read_parquet(te_path)

    if "target" not in tr_df.columns:
        raise ValueError(f"'target' column missing in {tr_path}")
    y = tr_df["target"].to_numpy(dtype=np.float64)
    tr_df = tr_df.drop(columns=["target"])

    if "id" in tr_df.columns:
        tr_df = tr_df.drop(columns=["id"])
    if "id" in te_df.columns:
        test_ids = te_df["id"].to_numpy()
        te_df = te_df.drop(columns=["id"])
    else:
        test_ids = te_df.index.to_numpy()

    feat_cols = list(tr_df.columns)
    missing = [c for c in feat_cols if c not in te_df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} columns in {te_path}, e.g. {missing[:5]}")
    te_df = te_df[feat_cols]

    valid = np.isfinite(y)
    if not np.all(valid):
        tr_df = tr_df.iloc[valid]
        y = y[valid]

    X_tr = tr_df.to_numpy(dtype=np.float64, copy=True)
    X_te = te_df.to_numpy(dtype=np.float64, copy=True)
    return X_tr, y, X_te, test_ids, feat_cols


def split_feature_indices(feat_cols):
    mm_idx, med_idx, mpa_idx, orb_idx, orbe_idx = [], [], [], [], []
    for i, c in enumerate(feat_cols):
        if c == "orb__orb_1024":
            orbe_idx.append(i)
        elif c.startswith("mace_medium__"):
            med_idx.append(i)
        elif c.startswith("mace_mpa__"):
            mpa_idx.append(i)
        elif c.startswith("orb__"):
            orb_idx.append(i)
        elif c.startswith("mm__"):
            mm_idx.append(i)
        else:
            mm_idx.append(i)
    return {
        "mm": np.array(mm_idx, dtype=np.int64),
        "med": np.array(med_idx, dtype=np.int64),
        "mpa": np.array(mpa_idx, dtype=np.int64),
        "orb": np.array(orb_idx, dtype=np.int64),
        "orbe": np.array(orbe_idx, dtype=np.int64),
    }


def make_stratified_folds(y, n_splits=5, seed=42):
    n = len(y)
    for n_q in (10, 8, 6, 5, 4, 3, 2):
        if n < n_q * n_splits:
            continue
        try:
            bins = pd.qcut(y, q=n_q, labels=False, duplicates="drop")
            bins = np.asarray(bins, dtype=np.int64)
            _, counts = np.unique(bins, return_counts=True)
            if len(counts) >= 2 and np.min(counts) >= n_splits:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                fold_id = np.empty(n, dtype=np.int64)
                for f, (_, va) in enumerate(skf.split(np.zeros(n), bins)):
                    fold_id[va] = f
                return fold_id
        except Exception:
            continue
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_id = np.empty(n, dtype=np.int64)
    for f, (_, va) in enumerate(kf.split(np.zeros(n))):
        fold_id[va] = f
    return fold_id


def make_subfolds_from_ids(fold_id):
    uniq = np.unique(fold_id)
    splits = []
    for f in uniq:
        tr_idx = np.where(fold_id != f)[0]
        va_idx = np.where(fold_id == f)[0]
        splits.append((tr_idx, va_idx))
    return splits


class TargetTransform:
    def __init__(self, kind="asinh"):
        self.kind = kind
        self.y_min = 0.0
        self.y_max = 1.0
        self.y_med = 0.0
        self.y_floor = 0.0
        self.y_ceil = 2500.0
        self.scale = 40.0
        self.shift = 10.0
        self.pt = None
        self.z_lo = -10.0
        self.z_hi = 10.0

    def fit(self, y_tr):
        y = np.asarray(y_tr, dtype=np.float64)
        self.y_min = float(np.min(y))
        self.y_max = float(np.max(y))
        self.y_med = float(np.median(y))
        if self.y_min >= 0.0:
            self.y_floor = 0.0
        else:
            self.y_floor = self.y_min - max(25.0, abs(self.y_min) * 0.25)
        self.y_ceil = max(self.y_max * 2.0, 2500.0)

        if self.kind == "asinh":
            self.scale = max(10.0, 0.5 * float(np.median(np.abs(y))))
        elif self.kind == "log_shift":
            self.shift = max(0.0, -self.y_min) + 10.0
        elif self.kind == "yeo_johnson":
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            pt.fit(y.reshape(-1, 1))
            self.pt = pt
            self.z_lo = float(pt.transform(np.array([[self.y_floor]], dtype=np.float64))[0, 0])
            self.z_hi = float(pt.transform(np.array([[self.y_ceil]], dtype=np.float64))[0, 0])
            if self.z_lo > self.z_hi:
                self.z_lo, self.z_hi = self.z_hi, self.z_lo
        elif self.kind != "raw":
            raise ValueError(f"Unknown target transform: {self.kind}")
        return self

    def transform(self, y):
        y_arr = np.asarray(y, dtype=np.float64)
        y_arr = np.where(np.isfinite(y_arr), y_arr, self.y_med)
        y_c = np.clip(y_arr, self.y_floor, self.y_ceil)
        if self.kind == "raw":
            return y_c
        if self.kind == "asinh":
            return np.arcsinh(y_c / self.scale)
        if self.kind == "log_shift":
            return np.log(np.maximum(y_c + self.shift, 1e-3))
        if self.kind == "yeo_johnson":
            z = self.pt.transform(y_c.reshape(-1, 1)).ravel()
            return np.clip(z, self.z_lo, self.z_hi)
        raise ValueError(self.kind)

    def inverse(self, z):
        z_arr = np.asarray(z, dtype=np.float64).ravel()
        if self.kind == "raw":
            y = z_arr
        elif self.kind == "asinh":
            y = self.scale * np.sinh(np.clip(z_arr, -12.0, 12.0))
        elif self.kind == "log_shift":
            y = np.exp(np.clip(z_arr, -20.0, 15.0)) - self.shift
        elif self.kind == "yeo_johnson":
            z_c = np.where(np.isfinite(z_arr), z_arr, 0.0)
            z_c = np.clip(z_c, self.z_lo, self.z_hi)
            y = self.pt.inverse_transform(z_c.reshape(-1, 1)).ravel()
        else:
            raise ValueError(self.kind)
        y = np.where(np.isfinite(y), y, self.y_med)
        return np.clip(y, self.y_floor, self.y_ceil)


def clean_block_pair(X_tr_raw, X_ev_raw, is_scalar=False):
    n_tr = X_tr_raw.shape[0]
    n_ev = X_ev_raw.shape[0]
    if X_tr_raw.shape[1] == 0:
        empty_tr = np.zeros((n_tr, 0), dtype=np.float64)
        empty_ev = np.zeros((n_ev, 0), dtype=np.float64)
        return empty_tr, empty_ev, empty_tr, empty_ev, empty_tr, empty_ev

    tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, np.nan)
    ev = np.where(np.isfinite(X_ev_raw), X_ev_raw, np.nan)

    valid_cols = np.any(np.isfinite(tr), axis=0)
    if not np.any(valid_cols):
        empty_tr = np.zeros((n_tr, 0), dtype=np.float64)
        empty_ev = np.zeros((n_ev, 0), dtype=np.float64)
        return empty_tr, empty_ev, empty_tr, empty_ev, empty_tr, empty_ev

    tr = tr[:, valid_cols]
    ev = ev[:, valid_cols]
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    tr_nan = np.isnan(tr)
    if np.any(tr_nan):
        tr[tr_nan] = np.take(med, np.where(tr_nan)[1])
    ev_nan = np.isnan(ev)
    if np.any(ev_nan):
        ev[ev_nan] = np.take(med, np.where(ev_nan)[1])

    sd = np.std(tr, axis=0)
    keep = sd > 1e-7
    if not np.any(keep):
        empty_tr = np.zeros((n_tr, 0), dtype=np.float64)
        empty_ev = np.zeros((n_ev, 0), dtype=np.float64)
        return empty_tr, empty_ev, empty_tr, empty_ev, empty_tr, empty_ev

    tr = tr[:, keep]
    ev = ev[:, keep]
    mu = np.mean(tr, axis=0)
    sd = sd[keep]

    z_tr = np.clip((tr - mu) / sd, -10.0, 10.0)
    z_ev = np.clip((ev - mu) / sd, -10.0, 10.0)

    if is_scalar:
        empty_tr = np.zeros((n_tr, 0), dtype=np.float64)
        empty_ev = np.zeros((n_ev, 0), dtype=np.float64)
        return z_tr, z_ev, empty_tr, empty_ev, empty_tr, empty_ev

    inv_sqd = 1.0 / math.sqrt(z_tr.shape[1])
    n_tr_l2 = np.linalg.norm(z_tr, axis=1, keepdims=True)
    n_ev_l2 = np.linalg.norm(z_ev, axis=1, keepdims=True)
    norms_tr = np.hstack([n_tr_l2 * inv_sqd, np.mean(np.abs(z_tr), axis=1, keepdims=True)])
    norms_ev = np.hstack([n_ev_l2 * inv_sqd, np.mean(np.abs(z_ev), axis=1, keepdims=True)])

    l2n_tr = z_tr / np.maximum(n_tr_l2, 1e-8)
    l2n_ev = z_ev / np.maximum(n_ev_l2, 1e-8)
    return z_tr, z_ev, l2n_tr, l2n_ev, norms_tr, norms_ev


def fit_transform_pca(Z_tr, Z_ev, n_comp):
    if Z_tr.shape[1] == 0:
        return (
            np.zeros((Z_tr.shape[0], 0), dtype=np.float32),
            np.zeros((Z_ev.shape[0], 0), dtype=np.float32),
        )
    k = min(n_comp, Z_tr.shape[0] - 2, Z_tr.shape[1])
    if k <= 0:
        return (
            np.zeros((Z_tr.shape[0], 0), dtype=np.float32),
            np.zeros((Z_ev.shape[0], 0), dtype=np.float32),
        )
    mu = np.mean(Z_tr, axis=0, keepdims=True)
    tr_c = Z_tr - mu
    ev_c = Z_ev - mu
    _, _, vt = np.linalg.svd(tr_c, full_matrices=False)
    w = vt[:k].T
    return (tr_c @ w).astype(np.float32), (ev_c @ w).astype(np.float32)


def positive_median_triu(D):
    iu = np.triu_indices(D.shape[0], k=1)
    vals = D[iu]
    pos = vals[vals > 1e-12]
    return float(np.median(pos)) if pos.size > 0 else 1.0


def hstack_f32(parts):
    valid = [p.astype(np.float32, copy=False) for p in parts if p.shape[1] > 0]
    if not valid:
        raise ValueError("Attempted to hstack empty feature list")
    return np.ascontiguousarray(np.hstack(valid), dtype=np.float32)


def prepare_split_bundle(X_tr_all, X_ev_all, idx_map):
    blocks = {}
    for b in ("mm", "med", "mpa", "orb", "orbe"):
        cols = idx_map[b]
        z_tr, z_ev, l2n_tr, l2n_ev, norms_tr, norms_ev = clean_block_pair(
            X_tr_all[:, cols], X_ev_all[:, cols], is_scalar=(b == "orbe")
        )
        blocks[b] = {
            "z_tr": z_tr,
            "z_ev": z_ev,
            "l2n_tr": l2n_tr,
            "l2n_ev": l2n_ev,
            "norms_tr": norms_tr,
            "norms_ev": norms_ev,
        }

    # Distance matrices normalized by median positive training distance (fit on tr only)
    dists = {"l2": {}, "l1": {}, "l2n": {}}
    for b in ("mm", "med", "mpa", "orb", "orbe"):
        z_tr = blocks[b]["z_tr"]
        z_ev = blocks[b]["z_ev"]
        if z_tr.shape[1] == 0:
            continue
        d2_tr = np.maximum(euclidean_distances(z_tr, z_tr), 0.0)
        np.fill_diagonal(d2_tr, 0.0)
        d2_ev = np.maximum(euclidean_distances(z_ev, z_tr), 0.0)
        m2 = positive_median_triu(d2_tr)
        dists["l2"][b] = (d2_tr / m2, d2_ev / m2)

        d1_tr = np.maximum(manhattan_distances(z_tr, z_tr), 0.0)
        np.fill_diagonal(d1_tr, 0.0)
        d1_ev = np.maximum(manhattan_distances(z_ev, z_tr), 0.0)
        m1 = positive_median_triu(d1_tr)
        dists["l1"][b] = (d1_tr / m1, d1_ev / m1)

        if b != "orbe":
            u_tr = blocks[b]["l2n_tr"]
            u_ev = blocks[b]["l2n_ev"]
            dn_tr = np.maximum(euclidean_distances(u_tr, u_tr), 0.0)
            np.fill_diagonal(dn_tr, 0.0)
            dn_ev = np.maximum(euclidean_distances(u_ev, u_tr), 0.0)
            mn = positive_median_triu(dn_tr)
            dists["l2n"][b] = (dn_tr / mn, dn_ev / mn)

    # Precompute PCA blocks once per split (reused across transforms and models)
    pca = {}
    for b, k_list in (("med", (64,)), ("mpa", (64,)), ("orb", (64,)), ("mm", (16,))):
        pca[b] = fit_transform_pca(blocks[b]["z_tr"], blocks[b]["z_ev"], k_list[0])
    for b in ("med", "mpa", "orb"):
        pca[f"{b}_l2n"] = fit_transform_pca(blocks[b]["l2n_tr"], blocks[b]["l2n_ev"], 16)

    emb_norms_tr = hstack_f32([blocks[b]["norms_tr"] for b in ("med", "mpa", "orb")])
    emb_norms_ev = hstack_f32([blocks[b]["norms_ev"] for b in ("med", "mpa", "orb")])

    mm_z_tr = blocks["mm"]["z_tr"].astype(np.float32)
    mm_z_ev = blocks["mm"]["z_ev"].astype(np.float32)
    orbe_z_tr = blocks["orbe"]["z_tr"].astype(np.float32)
    orbe_z_ev = blocks["orbe"]["z_ev"].astype(np.float32)

    views = {
        "blk": (
            hstack_f32([
                mm_z_tr, orbe_z_tr,
                pca["med"][0][:, :24], pca["mpa"][0][:, :24], pca["orb"][0][:, :24],
                emb_norms_tr,
            ]),
            hstack_f32([
                mm_z_ev, orbe_z_ev,
                pca["med"][1][:, :24], pca["mpa"][1][:, :24], pca["orb"][1][:, :24],
                emb_norms_ev,
            ]),
        ),
        "emb": (
            hstack_f32([
                orbe_z_tr,
                pca["med"][0][:, :40], pca["mpa"][0][:, :40], pca["orb"][0][:, :40],
                pca["med_l2n"][0], pca["mpa_l2n"][0], pca["orb_l2n"][0],
                emb_norms_tr,
            ]),
            hstack_f32([
                orbe_z_ev,
                pca["med"][1][:, :40], pca["mpa"][1][:, :40], pca["orb"][1][:, :40],
                pca["med_l2n"][1], pca["mpa_l2n"][1], pca["orb_l2n"][1],
                emb_norms_ev,
            ]),
        ),
        "med": (
            hstack_f32([mm_z_tr, orbe_z_tr, pca["med"][0][:, :64], blocks["med"]["norms_tr"]]),
            hstack_f32([mm_z_ev, orbe_z_ev, pca["med"][1][:, :64], blocks["med"]["norms_ev"]]),
        ),
        "mpa": (
            hstack_f32([mm_z_tr, orbe_z_tr, pca["mpa"][0][:, :64], blocks["mpa"]["norms_tr"]]),
            hstack_f32([mm_z_ev, orbe_z_ev, pca["mpa"][1][:, :64], blocks["mpa"]["norms_ev"]]),
        ),
        "orb": (
            hstack_f32([mm_z_tr, orbe_z_tr, pca["orb"][0][:, :64], blocks["orb"]["norms_tr"]]),
            hstack_f32([mm_z_ev, orbe_z_ev, pca["orb"][1][:, :64], blocks["orb"]["norms_ev"]]),
        ),
        "mm": (
            hstack_f32([mm_z_tr, orbe_z_tr, blocks["mm"]["norms_tr"]]),
            hstack_f32([mm_z_ev, orbe_z_ev, blocks["mm"]["norms_ev"]]),
        ),
        "fused_base": (
            hstack_f32([
                mm_z_tr, orbe_z_tr,
                pca["med"][0][:, :16], pca["mpa"][0][:, :16], pca["orb"][0][:, :16],
                emb_norms_tr,
            ]),
            hstack_f32([
                mm_z_ev, orbe_z_ev,
                pca["med"][1][:, :16], pca["mpa"][1][:, :16], pca["orb"][1][:, :16],
                emb_norms_ev,
            ]),
        ),
        "meta_base": (
            hstack_f32([orbe_z_tr, pca["mm"][0], emb_norms_tr]),
            hstack_f32([orbe_z_ev, pca["mm"][1], emb_norms_ev]),
        ),
        "full_raw": (
            hstack_f32([
                blocks["mm"]["z_tr"], blocks["med"]["z_tr"], blocks["mpa"]["z_tr"],
                blocks["orb"]["z_tr"], blocks["orbe"]["z_tr"], emb_norms_tr,
            ]),
            hstack_f32([
                blocks["mm"]["z_ev"], blocks["med"]["z_ev"], blocks["mpa"]["z_ev"],
                blocks["orb"]["z_ev"], blocks["orbe"]["z_ev"], emb_norms_ev,
            ]),
        ),
    }

    return {"blocks": blocks, "dists": dists, "views": views}


def concat_blocks(blocks, names, which="tr"):
    key = "z_tr" if which == "tr" else "z_ev"
    parts = [blocks[b][key] for b in names if blocks[b][key].shape[1] > 0]
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float64)


def ridge_loocv_predict(X_tr, y_tr_raw, X_ev, tt, alphas):
    y_t = tt.transform(y_tr_raw)
    ym = float(np.mean(y_t))
    ys = max(float(np.std(y_t)), 1e-6)
    y_s = (y_t - ym) / ys

    mu_x = np.mean(X_tr, axis=0, keepdims=True)
    tr_c = X_tr - mu_x
    u, s, vt = np.linalg.svd(tr_c, full_matrices=False)
    s2 = s * s
    ut_y = u.T @ y_s
    u2 = u * u
    n = float(len(y_s))

    best_mae = np.inf
    best_a = alphas[0]
    for a in alphas:
        f = s2 / (s2 + a)
        yh_s = u @ (f * ut_y)
        h = u2 @ f + (1.0 / n)
        y_loo_s = y_s - (y_s - yh_s) / np.maximum(1.0 - h, 1e-6)
        mae = float(np.mean(np.abs(y_tr_raw - tt.inverse(y_loo_s * ys + ym))))
        if mae < best_mae:
            best_mae = mae
            best_a = a

    w = vt.T @ ((s / (s2 + best_a)) * ut_y)
    pred_s = (X_ev - mu_x) @ w
    return tt.inverse(pred_s * ys + ym)


def make_kernel(D, kind, gamma):
    if kind == "exp" or kind == "lap":
        return np.exp(-gamma * D)
    if kind == "m32":
        s = math.sqrt(3.0) * gamma * D
        return (1.0 + s) * np.exp(-s)
    if kind == "rbf":
        return np.exp(-gamma * (D * D))
    raise ValueError(f"Unknown kernel kind: {kind}")


def build_mkl_kernels(dists, metric, kind, weights, gamma):
    d_map = dists[metric]
    active = [(b, w) for b, w in weights.items() if w > 0.0 and b in d_map]
    w_sum = sum(w for _, w in active)
    if w_sum <= 0.0:
        raise ValueError("No active blocks for MKL kernel")
    k_tr = None
    k_ev = None
    for b, w in active:
        wn = w / w_sum
        d_tr, d_ev = d_map[b]
        kt = wn * make_kernel(d_tr, kind, gamma)
        ke = wn * make_kernel(d_ev, kind, gamma)
        if k_tr is None:
            k_tr = kt
            k_ev = ke
        else:
            k_tr = k_tr + kt
            k_ev = k_ev + ke
    k_tr = 0.5 * (k_tr + k_tr.T)
    return k_tr, k_ev


def krr_loocv_predict(K_tr, y_tr_raw, K_ev, tt, alphas):
    y_t = tt.transform(y_tr_raw)
    ym = float(np.mean(y_t))
    ys = max(float(np.std(y_t)), 1e-6)
    y_s = (y_t - ym) / ys

    rm = np.mean(K_tr, axis=1, keepdims=True)
    cm = np.mean(K_tr, axis=0, keepdims=True)
    tm = float(np.mean(K_tr))
    kc_tr = K_tr - rm - cm + tm
    kc_tr = 0.5 * (kc_tr + kc_tr.T)

    evals, evecs = np.linalg.eigh(kc_tr)
    evals = np.maximum(evals, 0.0)
    vt_y = evecs.T @ y_s
    v2 = evecs * evecs
    n = float(len(y_s))

    best_mae = np.inf
    best_a = alphas[0]
    for a in alphas:
        f = evals / (evals + a)
        yh_s = evecs @ (f * vt_y)
        h = v2 @ f + (1.0 / n)
        y_loo_s = y_s - (y_s - yh_s) / np.maximum(1.0 - h, 1e-6)
        mae = float(np.mean(np.abs(y_tr_raw - tt.inverse(y_loo_s * ys + ym))))
        if mae < best_mae:
            best_mae = mae
            best_a = a

    ev_rm = np.mean(K_ev, axis=1, keepdims=True)
    kc_ev = K_ev - ev_rm - cm + tm
    coeff = evecs @ ((1.0 / (evals + best_a)) * vt_y)
    pred_s = kc_ev @ coeff
    return tt.inverse(pred_s * ys + ym)


def svr_cv_predict_from_kernels(kernel_pairs, y_tr_raw, tt_kind, subfolds, cs, epsilons):
    n = len(y_tr_raw)
    fold_tts = []
    fold_ys = []
    for tr_idx, va_idx in subfolds:
        ft = TargetTransform(tt_kind).fit(y_tr_raw[tr_idx])
        yt = ft.transform(y_tr_raw[tr_idx])
        ym = float(np.median(yt))
        ys = max(float(np.std(yt)), 1e-6)
        fold_tts.append((tr_idx, va_idx, ft, ym, ys))
        fold_ys.append((yt - ym) / ys)

    best_mae = np.inf
    best_cfg = (0, cs[0], epsilons[0])
    for k_idx, (k_tr, _) in enumerate(kernel_pairs):
        for c_val in cs:
            for eps in epsilons:
                errs = []
                for f_idx, (tr_idx, va_idx, ft, ym, ys) in enumerate(fold_tts):
                    svr = SVR(kernel="precomputed", C=c_val, epsilon=eps, tol=1e-3, max_iter=10000, cache_size=128)
                    svr.fit(k_tr[np.ix_(tr_idx, tr_idx)], fold_ys[f_idx])
                    pred_s = svr.predict(k_tr[np.ix_(va_idx, tr_idx)])
                    pred_raw = ft.inverse(pred_s * ys + ym)
                    errs.append(np.abs(y_tr_raw[va_idx] - pred_raw))
                mae = float(np.mean(np.concatenate(errs)))
                if mae < best_mae:
                    best_mae = mae
                    best_cfg = (k_idx, c_val, eps)

    bk, bc, be = best_cfg
    k_tr, k_ev = kernel_pairs[bk]
    ft_full = TargetTransform(tt_kind).fit(y_tr_raw)
    yt_full = ft_full.transform(y_tr_raw)
    ym_f = float(np.median(yt_full))
    ys_f = max(float(np.std(yt_full)), 1e-6)
    svr_f = SVR(kernel="precomputed", C=bc, epsilon=be, tol=1e-3, max_iter=10000, cache_size=128)
    svr_f.fit(k_tr, (yt_full - ym_f) / ys_f)
    return ft_full.inverse(svr_f.predict(k_ev) * ys_f + ym_f)


def pls_cv_predict(X_tr, y_tr_raw, X_ev, tt_kind, subfolds, comp_grid):
    best_mae = np.inf
    best_k = comp_grid[0]
    for k in comp_grid:
        errs = []
        for tr_idx, va_idx in subfolds:
            kk = min(k, len(tr_idx) - 2, X_tr.shape[1])
            if kk <= 0:
                continue
            ft = TargetTransform(tt_kind).fit(y_tr_raw[tr_idx])
            yt = ft.transform(y_tr_raw[tr_idx])
            pls = PLSRegression(n_components=kk, scale=False)
            pls.fit(X_tr[tr_idx], yt)
            pred_raw = ft.inverse(pls.predict(X_tr[va_idx]).ravel())
            errs.append(np.abs(y_tr_raw[va_idx] - pred_raw))
        if errs:
            mae = float(np.mean(np.concatenate(errs)))
            if mae < best_mae:
                best_mae = mae
                best_k = k

    ft_full = TargetTransform(tt_kind).fit(y_tr_raw)
    yt_full = ft_full.transform(y_tr_raw)
    kk = min(best_k, len(y_tr_raw) - 2, X_tr.shape[1])
    pls_f = PLSRegression(n_components=kk, scale=False)
    pls_f.fit(X_tr, yt_full)
    return ft_full.inverse(pls_f.predict(X_ev).ravel())


def weighted_median_rows(P, w):
    w = np.asarray(w, dtype=np.float64)
    keep = w > 1e-12
    if not np.any(keep):
        return np.median(P, axis=1)
    pk = P[:, keep]
    wk = w[keep]
    wk = wk / wk.sum()
    order = np.argsort(pk, axis=1)
    p_sorted = np.take_along_axis(pk, order, axis=1)
    w_sorted = wk[order]
    cw = np.cumsum(w_sorted, axis=1)
    rows = np.arange(pk.shape[0])
    idx_lo = np.argmax(cw >= 0.5, axis=1)
    idx_hi = np.argmax(cw > 0.5, axis=1)
    return 0.5 * (p_sorted[rows, idx_lo] + p_sorted[rows, idx_hi])


def knn_wmed_loo_predict(D_tr, y_tr_raw, D_ev, ks, betas):
    n = D_tr.shape[0]
    d_loo = D_tr.copy()
    np.fill_diagonal(d_loo, np.inf)
    order_loo = np.argsort(d_loo, axis=1)
    d_loo_sorted = np.take_along_axis(d_loo, order_loo, axis=1)
    y_loo_sorted = y_tr_raw[order_loo]

    best_mae = np.inf
    best_cfg = (ks[0], betas[0])
    for k in ks:
        kk = min(k, n - 1)
        dk = d_loo_sorted[:, :kk]
        yk = y_loo_sorted[:, :kk]
        for beta in betas:
            wk = np.exp(-beta * dk)
            wsum = np.sum(wk, axis=1, keepdims=True)
            wk = np.where(wsum > 1e-15, wk / np.maximum(wsum, 1e-15), 1.0 / kk)
            preds = np.empty(n, dtype=np.float64)
            # Vectorized per-row weighted median over k sorted neighbor targets
            yo = np.argsort(yk, axis=1)
            ys = np.take_along_axis(yk, yo, axis=1)
            ws = np.take_along_axis(wk, yo, axis=1)
            cw = np.cumsum(ws, axis=1)
            rows = np.arange(n)
            il = np.argmax(cw >= 0.5, axis=1)
            ih = np.argmax(cw > 0.5, axis=1)
            preds = 0.5 * (ys[rows, il] + ys[rows, ih])
            mae = float(np.mean(np.abs(y_tr_raw - preds)))
            if mae < best_mae:
                best_mae = mae
                best_cfg = (kk, beta)

    bk, bb = best_cfg
    n_ev = D_ev.shape[0]
    ord_ev = np.argsort(D_ev, axis=1)[:, :bk]
    dk_ev = np.take_along_axis(D_ev, ord_ev, axis=1)
    yk_ev = y_tr_raw[ord_ev]
    wk_ev = np.exp(-bb * dk_ev)
    wsum_ev = np.sum(wk_ev, axis=1, keepdims=True)
    wk_ev = np.where(wsum_ev > 1e-15, wk_ev / np.maximum(wsum_ev, 1e-15), 1.0 / bk)
    yo = np.argsort(yk_ev, axis=1)
    ys = np.take_along_axis(yk_ev, yo, axis=1)
    ws = np.take_along_axis(wk_ev, yo, axis=1)
    cw = np.cumsum(ws, axis=1)
    rows = np.arange(n_ev)
    il = np.argmax(cw >= 0.5, axis=1)
    ih = np.argmax(cw > 0.5, axis=1)
    return 0.5 * (ys[rows, il] + ys[rows, ih])


def combined_distance(dists, metric, weights):
    d_map = dists[metric]
    active = [(b, w) for b, w in weights.items() if w > 0.0 and b in d_map]
    w_sum = sum(w for _, w in active)
    d_tr = None
    d_ev = None
    for b, w in active:
        wn = w / w_sum
        dt, de = d_map[b]
        d_tr = wn * dt if d_tr is None else d_tr + wn * dt
        d_ev = wn * de if d_ev is None else d_ev + wn * de
    return d_tr, d_ev


def lgbm_cv_predict(X_tr, y_tr_raw, X_ev, tt_kind, subfolds, configs, seed):
    best_mae = np.inf
    best_cfg = configs[0]
    for cfg in configs:
        errs = []
        for f_i, (tr_idx, va_idx) in enumerate(subfolds):
            ft = TargetTransform(tt_kind).fit(y_tr_raw[tr_idx])
            yt = ft.transform(y_tr_raw[tr_idx])
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_jobs=3,
                verbose=-1,
                force_col_wise=True,
                deterministic=True,
                random_state=seed + f_i,
                **cfg,
            )
            model.fit(X_tr[tr_idx], yt)
            pred_raw = ft.inverse(model.predict(X_tr[va_idx]))
            errs.append(np.abs(y_tr_raw[va_idx] - pred_raw))
        mae = float(np.mean(np.concatenate(errs)))
        if mae < best_mae:
            best_mae = mae
            best_cfg = cfg

    ft_full = TargetTransform(tt_kind).fit(y_tr_raw)
    yt_full = ft_full.transform(y_tr_raw)
    model_f = lgb.LGBMRegressor(
        objective="regression_l1",
        n_jobs=3,
        verbose=-1,
        force_col_wise=True,
        deterministic=True,
        random_state=seed,
        **best_cfg,
    )
    model_f.fit(X_tr, yt_full)
    return ft_full.inverse(model_f.predict(X_ev))


def build_nested_oof_features(bundle, y_tr_raw, seed):
    """
    Strictly out-of-fold 16 full-rank scalar predictions (in meV/atom) for X_tr,
    and full-tr-refit predictions for X_ev. Zero leakage from X_ev or y_ev.
    """
    blocks = bundle["blocks"]
    dists = bundle["dists"]
    n_tr = len(y_tr_raw)
    n_ev = blocks["mm"]["z_ev"].shape[0]
    n_meta = 16
    z_oof_tr = np.zeros((n_tr, n_meta), dtype=np.float64)
    z_oof_ev = np.zeros((n_ev, n_meta), dtype=np.float64)

    ridge_alphas = np.logspace(-1, 6, 29)
    krr_alphas = np.logspace(-3, 2, 21)

    x_blocks = {
        "mm": (blocks["mm"]["z_tr"], blocks["mm"]["z_ev"]),
        "med": (blocks["med"]["z_tr"], blocks["med"]["z_ev"]),
        "mpa": (blocks["mpa"]["z_tr"], blocks["mpa"]["z_ev"]),
        "orb": (blocks["orb"]["z_tr"], blocks["orb"]["z_ev"]),
        "all": (
            concat_blocks(blocks, ("mm", "med", "mpa", "orb", "orbe"), "tr"),
            concat_blocks(blocks, ("mm", "med", "mpa", "orb", "orbe"), "ev"),
        ),
    }

    w_eq = {"mm": 0.25, "med": 0.23, "mpa": 0.23, "orb": 0.23, "orbe": 0.06}
    w_emb = {"med": 1.0, "mpa": 1.0, "orb": 1.0}
    k_lap_tr, k_lap_ev = build_mkl_kernels(dists, "l1", "lap", w_eq, 1.0)
    k_m32_tr, k_m32_ev = build_mkl_kernels(dists, "l2", "m32", w_eq, 1.0)
    k_l2n_tr, k_l2n_ev = build_mkl_kernels(dists, "l2n", "exp", w_eq, 1.0)
    k_exp_tr, k_exp_ev = build_mkl_kernels(dists, "l2", "exp", w_eq, 1.0)
    k_blk_exp = {}
    for b in ("mm", "med", "mpa", "orb"):
        d_tr_b, d_ev_b = dists["l2"][b]
        k_blk_exp[b] = (make_kernel(d_tr_b, "exp", 1.0), make_kernel(d_ev_b, "exp", 1.0))
    d_knn_tr, d_knn_ev = combined_distance(dists, "l2n", w_emb)

    def fit_pred_16(tr_idx, va_idx, is_ev=False):
        y_in = y_tr_raw[tr_idx]
        tt = TargetTransform("asinh").fit(y_in)
        yt_in = tt.transform(y_in)
        ym = float(np.median(yt_in))
        ys = max(float(np.std(yt_in)), 1e-6)
        y_svr = (yt_in - ym) / ys

        m_out = va_idx.shape[0] if not is_ev else n_ev
        out = np.empty((m_out, n_meta), dtype=np.float64)
        col = 0

        for name in ("mm", "med", "mpa", "orb", "all"):
            xt, xe = x_blocks[name]
            q_ev = xe if is_ev else xt[va_idx]
            out[:, col] = ridge_loocv_predict(xt[tr_idx], y_in, q_ev, tt, ridge_alphas)
            col += 1

        for name in ("mm", "med", "mpa", "orb"):
            kt, ke = k_blk_exp[name]
            q_ev = ke if is_ev else kt[np.ix_(va_idx, tr_idx)]
            out[:, col] = krr_loocv_predict(kt[np.ix_(tr_idx, tr_idx)], y_in, q_ev, tt, krr_alphas)
            col += 1

        for kt, ke in ((k_lap_tr, k_lap_ev), (k_m32_tr, k_m32_ev), (k_l2n_tr, k_l2n_ev)):
            q_ev = ke if is_ev else kt[np.ix_(va_idx, tr_idx)]
            out[:, col] = krr_loocv_predict(kt[np.ix_(tr_idx, tr_idx)], y_in, q_ev, tt, krr_alphas)
            col += 1

        for kt, ke in ((k_exp_tr, k_exp_ev), (k_lap_tr, k_lap_ev)):
            q_ev = ke if is_ev else kt[np.ix_(va_idx, tr_idx)]
            svr = SVR(kernel="precomputed", C=3.0, epsilon=0.02, tol=1e-3, max_iter=10000, cache_size=128)
            svr.fit(kt[np.ix_(tr_idx, tr_idx)], y_svr)
            out[:, col] = tt.inverse(svr.predict(q_ev) * ys + ym)
            col += 1

        xt_all, xe_all = x_blocks["all"]
        q_ev_all = xe_all if is_ev else xt_all[va_idx]
        kk = min(8, len(tr_idx) - 2, xt_all.shape[1])
        pls = PLSRegression(n_components=kk, scale=False)
        pls.fit(xt_all[tr_idx], yt_in)
        out[:, col] = tt.inverse(pls.predict(q_ev_all).ravel())
        col += 1

        dk_ev = d_knn_ev if is_ev else d_knn_tr[np.ix_(va_idx, tr_idx)]
        ord_k = np.argsort(dk_ev, axis=1)[:, :10]
        ds = np.take_along_axis(dk_ev, ord_k, axis=1)
        ys_k = y_in[ord_k]
        wk = np.exp(-4.0 * ds)
        ws = np.sum(wk, axis=1, keepdims=True)
        wk = np.where(ws > 1e-15, wk / np.maximum(ws, 1e-15), 1.0 / wk.shape[1])
        yo = np.argsort(ys_k, axis=1)
        yss = np.take_along_axis(ys_k, yo, axis=1)
        wss = np.take_along_axis(wk, yo, axis=1)
        cw = np.cumsum(wss, axis=1)
        rr = np.arange(m_out)
        out[:, col] = 0.5 * (yss[rr, np.argmax(cw >= 0.5, axis=1)] + yss[rr, np.argmax(cw > 0.5, axis=1)])
        return out

    sub_fid = make_stratified_folds(y_tr_raw, n_splits=5, seed=seed)
    for tr_idx, va_idx in make_subfolds_from_ids(sub_fid):
        z_oof_tr[va_idx] = fit_pred_16(tr_idx, va_idx, is_ev=False)
    z_oof_ev[:] = fit_pred_16(np.arange(n_tr), np.empty(0, dtype=np.int64), is_ev=True)
    return z_oof_tr, z_oof_ev


def fit_predict_non_tabpfn(bundle, y_tr_raw, seed):
    blocks = bundle["blocks"]
    dists = bundle["dists"]
    views = bundle["views"]
    preds = {}

    sub_fid = make_stratified_folds(y_tr_raw, n_splits=5, seed=seed)
    subfolds = make_subfolds_from_ids(sub_fid)

    tt_asinh = TargetTransform("asinh").fit(y_tr_raw)
    tt_log = TargetTransform("log_shift").fit(y_tr_raw)
    ridge_alphas = np.logspace(-1, 6, 29)
    krr_alphas = np.logspace(-3, 2, 21)

    x_mm_tr = concat_blocks(blocks, ("mm", "orbe"), "tr")
    x_mm_ev = concat_blocks(blocks, ("mm", "orbe"), "ev")
    x_emb_tr = concat_blocks(blocks, ("med", "mpa", "orb", "orbe"), "tr")
    x_emb_ev = concat_blocks(blocks, ("med", "mpa", "orb", "orbe"), "ev")
    x_all_tr = concat_blocks(blocks, ("mm", "med", "mpa", "orb", "orbe"), "tr")
    x_all_ev = concat_blocks(blocks, ("mm", "med", "mpa", "orb", "orbe"), "ev")

    # 1. Analytical-LOOCV Ridge
    preds["ridge_mm"] = ridge_loocv_predict(x_mm_tr, y_tr_raw, x_mm_ev, tt_asinh, ridge_alphas)
    preds["ridge_emb"] = ridge_loocv_predict(x_emb_tr, y_tr_raw, x_emb_ev, tt_asinh, ridge_alphas)
    preds["ridge_all"] = ridge_loocv_predict(x_all_tr, y_tr_raw, x_all_ev, tt_asinh, ridge_alphas)
    preds["ridge_all_log"] = ridge_loocv_predict(x_all_tr, y_tr_raw, x_all_ev, tt_log, ridge_alphas)

    # 2. PLS on transformed target
    preds["pls_all_asinh"] = pls_cv_predict(
        x_all_tr, y_tr_raw, x_all_ev, "asinh", subfolds, (2, 4, 6, 8, 12, 16)
    )

    # MKL principled weightings
    w_grid = [
        {"mm": 0.25, "med": 0.23, "mpa": 0.23, "orb": 0.23, "orbe": 0.06},
        {"mm": 0.10, "med": 0.28, "mpa": 0.28, "orb": 0.28, "orbe": 0.06},
        {"mm": 0.40, "med": 0.18, "mpa": 0.18, "orb": 0.18, "orbe": 0.06},
        {"med": 0.31, "mpa": 0.31, "orb": 0.31, "orbe": 0.07},
    ]
    w_grid_svr = w_grid[:3]
    gammas_krr = (0.2, 0.4, 0.7, 1.0, 1.6, 2.5)
    gammas_svr = (0.3, 0.6, 1.0, 1.8)
    cs_svr = (1.0, 3.0, 10.0, 30.0)
    eps_svr = (0.0, 0.03)

    # 3. Analytical-LOOCV MKL Kernel Ridge
    krr_specs = (
        ("krr_mkl_exp", "l2", "exp"),
        ("krr_mkl_lap", "l1", "lap"),
        ("krr_mkl_m32", "l2", "m32"),
        ("krr_mkl_l2n", "l2n", "exp"),
        ("krr_mkl_rbf", "l2", "rbf"),
    )
    for name, metric, kind in krr_specs:
        best_mae = np.inf
        best_pair = None
        for w in w_grid:
            for g in gammas_krr:
                k_tr, k_ev = build_mkl_kernels(dists, metric, kind, w, g)
                # Score exact LOOCV across alphas directly
                y_t = tt_asinh.transform(y_tr_raw)
                ym = float(np.mean(y_t))
                ys = max(float(np.std(y_t)), 1e-6)
                y_s = (y_t - ym) / ys
                rm = np.mean(k_tr, axis=1, keepdims=True)
                cm = np.mean(k_tr, axis=0, keepdims=True)
                tm = float(np.mean(k_tr))
                kc_tr = 0.5 * ((k_tr - rm - cm + tm) + (k_tr - rm - cm + tm).T)
                evals, evecs = np.linalg.eigh(kc_tr)
                evals = np.maximum(evals, 0.0)
                vt_y = evecs.T @ y_s
                v2 = evecs * evecs
                n_f = float(len(y_s))
                for a in krr_alphas:
                    f = evals / (evals + a)
                    yh_s = evecs @ (f * vt_y)
                    h = v2 @ f + (1.0 / n_f)
                    y_loo_s = y_s - (y_s - yh_s) / np.maximum(1.0 - h, 1e-6)
                    mae = float(np.mean(np.abs(y_tr_raw - tt_asinh.inverse(y_loo_s * ys + ym))))
                    if mae < best_mae:
                        best_mae = mae
                        best_pair = (k_ev, cm, tm, evals, evecs, vt_y, a, ym, ys)
        k_ev, cm, tm, evals, evecs, vt_y, best_a, ym, ys = best_pair
        kc_ev = k_ev - np.mean(k_ev, axis=1, keepdims=True) - cm + tm
        coeff = evecs @ ((1.0 / (evals + best_a)) * vt_y)
        preds[name] = tt_asinh.inverse((kc_ev @ coeff) * ys + ym)

    # 4. Inner-CV tuned MKL SVR
    for name, metric, kind, tt_kind in (
        ("svr_mkl_exp", "l2", "exp", "asinh"),
        ("svr_mkl_lap", "l1", "lap", "asinh"),
        ("svr_mkl_l2n", "l2n", "exp", "asinh"),
        ("svr_mkl_m32", "l2", "m32", "asinh"),
        ("svr_mkl_exp_raw", "l2", "exp", "raw"),
    ):
        kpairs = [build_mkl_kernels(dists, metric, kind, w, g) for w in w_grid_svr for g in gammas_svr]
        preds[name] = svr_cv_predict_from_kernels(kpairs, y_tr_raw, tt_kind, subfolds, cs_svr, eps_svr)

    # 5. Full-rank dual Linear SVR across all 3,226 features
    gram_tr = x_all_tr @ x_all_tr.T
    g_scale = max(float(np.mean(np.diag(gram_tr))), 1e-6)
    gram_tr = 0.5 * (gram_tr + gram_tr.T) / g_scale
    gram_ev = (x_all_ev @ x_all_tr.T) / g_scale
    preds["svr_lin_all"] = svr_cv_predict_from_kernels(
        [(gram_tr, gram_ev)], y_tr_raw, "asinh", subfolds, (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), (0.0, 0.03)
    )

    # 6. Single-block Matern-1/2 SVR specialists
    for b in ("mm", "med", "mpa", "orb"):
        d_tr_b, d_ev_b = dists["l2"][b]
        kpairs = [(make_kernel(d_tr_b, "exp", g), make_kernel(d_ev_b, "exp", g)) for g in gammas_svr]
        preds[f"svr_blk_{b}"] = svr_cv_predict_from_kernels(kpairs, y_tr_raw, "asinh", subfolds, cs_svr, eps_svr)

    # 7. Exact-LOO weighted-median kNN in embedding / all-block space
    d_e_tr, d_e_ev = combined_distance(dists, "l2n", {"med": 1.0, "mpa": 1.0, "orb": 1.0})
    preds["knn_wmed_emb"] = knn_wmed_loo_predict(
        d_e_tr, y_tr_raw, d_e_ev, (3, 5, 7, 10, 15, 22, 30), (0.0, 1.0, 2.0, 4.0, 8.0)
    )
    d_a1_tr, d_a1_ev = combined_distance(dists, "l1", {"mm": 0.25, "med": 0.23, "mpa": 0.23, "orb": 0.23, "orbe": 0.06})
    d_an_tr, d_an_ev = combined_distance(dists, "l2n", {"mm": 0.25, "med": 0.25, "mpa": 0.25, "orb": 0.25})
    preds["knn_wmed_all"] = knn_wmed_loo_predict(
        0.5 * (d_a1_tr + d_an_tr), y_tr_raw, 0.5 * (d_a1_ev + d_an_ev),
        (3, 5, 7, 10, 15, 22, 30), (0.0, 1.0, 2.0, 4.0, 8.0),
    )

    # 8. LightGBM (MAE loss) on raw target, asinh target, and full 3,226 raw dims
    x_blk_tr, x_blk_ev = views["blk"]
    lgb_blk_grid = [
        dict(n_estimators=220, learning_rate=0.04, num_leaves=7, min_child_samples=15,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=5.0),
        dict(n_estimators=320, learning_rate=0.03, num_leaves=15, min_child_samples=10,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_alpha=0.2, reg_lambda=3.0),
        dict(n_estimators=400, learning_rate=0.025, num_leaves=5, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=8.0),
    ]
    preds["lgbm_mae_blk_raw"] = lgbm_cv_predict(x_blk_tr, y_tr_raw, x_blk_ev, "raw", subfolds, lgb_blk_grid, seed)
    preds["lgbm_mae_blk_asinh"] = lgbm_cv_predict(x_blk_tr, y_tr_raw, x_blk_ev, "asinh", subfolds, lgb_blk_grid, seed + 17)

    x_full_tr, x_full_ev = views["full_raw"]
    lgb_full_grid = [
        dict(n_estimators=350, learning_rate=0.03, num_leaves=7, min_child_samples=15,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.15, reg_alpha=0.5, reg_lambda=5.0),
        dict(n_estimators=400, learning_rate=0.025, num_leaves=5, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.10, reg_alpha=1.0, reg_lambda=10.0),
    ]
    preds["lgbm_mae_full_asinh"] = lgbm_cv_predict(x_full_tr, y_tr_raw, x_full_ev, "asinh", subfolds, lgb_full_grid, seed + 31)

    # 9. ExtraTrees on asinh target
    yt_a = tt_asinh.transform(y_tr_raw)
    et_mse = ExtraTreesRegressor(
        n_estimators=500, criterion="squared_error", max_features=0.3,
        min_samples_leaf=2, n_jobs=3, random_state=seed,
    )
    et_mse.fit(x_blk_tr, yt_a)
    preds["et_blk_asinh_mse"] = tt_asinh.inverse(et_mse.predict(x_blk_ev))

    et_mae = ExtraTreesRegressor(
        n_estimators=220, criterion="absolute_error", max_features=0.3,
        min_samples_leaf=2, n_jobs=3, random_state=seed + 13,
    )
    et_mae.fit(x_blk_tr, yt_a)
    preds["et_blk_asinh_mae"] = tt_asinh.inverse(et_mae.predict(x_blk_ev))

    return preds


def run_tabpfn_median(X_tr, y_tr_raw, X_ev, tt_kind, device, n_estimators, seed):
    tt = TargetTransform(tt_kind).fit(y_tr_raw)
    yt = np.ascontiguousarray(tt.transform(y_tr_raw), dtype=np.float64)
    xt = np.ascontiguousarray(X_tr, dtype=np.float32)
    xe = np.ascontiguousarray(X_ev, dtype=np.float32)

    reg = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=n_estimators,
        random_state=seed,
    )
    reg.fit(xt, yt)
    pred_t = np.asarray(reg.predict(xe, output_type="median"), dtype=np.float64).ravel()
    pred_raw = tt.inverse(pred_t)
    del reg
    return pred_raw


def build_fused_view(base_tr, base_ev, oof_tr_raw, oof_ev_raw, tt_kind, y_tr_raw):
    tt = TargetTransform(tt_kind).fit(y_tr_raw)
    t_tr = np.column_stack([tt.transform(oof_tr_raw[:, j]) for j in range(oof_tr_raw.shape[1])]).astype(np.float32)
    t_ev = np.column_stack([tt.transform(oof_ev_raw[:, j]) for j in range(oof_ev_raw.shape[1])]).astype(np.float32)
    return hstack_f32([base_tr, t_tr]), hstack_f32([base_ev, t_ev])


def cleanup_memory(device):
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def project_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_simplex_huber_l2(P, y, lam=2.0, delta=0.25, max_iter=160):
    n, m = P.shape
    w = np.full(m, 1.0 / m, dtype=np.float64)

    def obj_and_grad(wv):
        r = P @ wv - y
        sq = np.sqrt(r * r + delta * delta)
        val = float(np.mean(sq - delta) + lam * np.dot(wv, wv))
        g = (P.T @ (r / sq)) / float(n) + 2.0 * lam * wv
        return val, g

    val, g = obj_and_grad(w)
    step = 0.05
    for _ in range(max_iter):
        accepted = False
        s = step
        for _ in range(28):
            w_new = project_simplex(w - s * g)
            d = w_new - w
            dn = float(np.dot(d, d))
            if dn < 1e-14:
                return w
            val_new, g_new = obj_and_grad(w_new)
            if val_new <= val + 1e-4 * float(np.dot(g, d)):
                w, val, g = w_new, val_new, g_new
                step = min(max(s * 1.5, 1e-10), 10.0)
                accepted = True
                break
            s *= 0.5
        if not accepted:
            break
    return w


def fit_caruana_l1(P, y, n_steps=20, n_bags=12, init_top_k=3, max_weight=0.45, seed=42):
    rng = np.random.default_rng(seed)
    n, m = P.shape
    total_w = np.zeros(m, dtype=np.float64)
    for b in range(n_bags):
        idx = np.arange(n) if b == 0 else rng.integers(0, n, size=n)
        pb = P[idx]
        yb = y[idx]
        maes_b = np.mean(np.abs(pb - yb[:, None]), axis=0)
        order = np.argsort(maes_b)
        counts = np.zeros(m, dtype=np.float64)
        k0 = min(init_top_k, m)
        for j in order[:k0]:
            counts[j] += 1.0
        cur_sum = pb @ counts
        cur_len = float(k0)
        for _ in range(n_steps):
            cand = (cur_sum[:, None] + pb) / (cur_len + 1.0)
            c_maes = np.mean(np.abs(cand - yb[:, None]), axis=0)
            if cur_len >= 5.0:
                too_heavy = (counts + 1.0) / (cur_len + 1.0) > max_weight + 1e-9
                if not np.all(too_heavy):
                    c_maes[too_heavy] = np.inf
            best_j = int(np.argmin(c_maes))
            counts[best_j] += 1.0
            cur_sum += pb[:, best_j]
            cur_len += 1.0
        total_w += counts / counts.sum()
    return total_w / total_w.sum()


def fit_caruana_asinh_l1(P, y, n_steps=20, n_bags=12, init_top_k=3, max_weight=0.45, seed=42):
    tt = TargetTransform("asinh").fit(y)
    z = np.column_stack([tt.transform(P[:, j]) for j in range(P.shape[1])])
    rng = np.random.default_rng(seed)
    n, m = z.shape
    total_w = np.zeros(m, dtype=np.float64)
    for b in range(n_bags):
        idx = np.arange(n) if b == 0 else rng.integers(0, n, size=n)
        pb = P[idx]
        zb = z[idx]
        yb = y[idx]
        maes_b = np.mean(np.abs(pb - yb[:, None]), axis=0)
        order = np.argsort(maes_b)
        counts = np.zeros(m, dtype=np.float64)
        k0 = min(init_top_k, m)
        for j in order[:k0]:
            counts[j] += 1.0
        cur_sum = zb @ counts
        cur_len = float(k0)
        for _ in range(n_steps):
            cand_z = (cur_sum[:, None] + zb) / (cur_len + 1.0)
            cand_y = tt.scale * np.sinh(np.clip(cand_z, -12.0, 12.0))
            cand_y = np.clip(cand_y, tt.y_floor, tt.y_ceil)
            c_maes = np.mean(np.abs(cand_y - yb[:, None]), axis=0)
            if cur_len >= 5.0:
                too_heavy = (counts + 1.0) / (cur_len + 1.0) > max_weight + 1e-9
                if not np.all(too_heavy):
                    c_maes[too_heavy] = np.inf
            best_j = int(np.argmin(c_maes))
            counts[best_j] += 1.0
            cur_sum += zb[:, best_j]
            cur_len += 1.0
        total_w += counts / counts.sum()
    return total_w / total_w.sum()


def fit_apply_strategy(strat, P_tr, y_tr, P_ev, seed):
    m = P_tr.shape[1]
    maes = np.mean(np.abs(P_tr - y_tr[:, None]), axis=0)
    order = np.argsort(maes)

    if strat == "best_single":
        w = np.zeros(m, dtype=np.float64)
        w[order[0]] = 1.0
        return w, "mean", None, P_ev[:, order[0]]

    if strat.startswith("top") and strat.endswith("_eq"):
        k = min(int(strat[3:].split("_")[0]), m)
        w = np.zeros(m, dtype=np.float64)
        w[order[:k]] = 1.0 / k
        return w, "mean", None, P_ev @ w

    if strat.startswith("top") and strat.endswith("_med"):
        k = min(int(strat[3:].split("_")[0]), m)
        w = np.zeros(m, dtype=np.float64)
        w[order[:k]] = 1.0 / k
        return w, "median", None, np.median(P_ev[:, order[:k]], axis=1)

    if strat == "top5_asinh_eq":
        k = min(5, m)
        tt = TargetTransform("asinh").fit(y_tr)
        w = np.zeros(m, dtype=np.float64)
        w[order[:k]] = 1.0 / k
        z_ev = np.mean(np.column_stack([tt.transform(P_ev[:, j]) for j in order[:k]]), axis=1)
        return w, "asinh_mean", tt, tt.inverse(z_ev)

    if strat == "caruana_l1":
        w = fit_caruana_l1(P_tr, y_tr, n_steps=20, n_bags=12, init_top_k=3, max_weight=0.45, seed=seed)
        return w, "mean", None, P_ev @ w

    if strat == "caruana_l1_wmed":
        w = fit_caruana_l1(P_tr, y_tr, n_steps=20, n_bags=12, init_top_k=3, max_weight=0.45, seed=seed)
        return w, "wmedian", None, weighted_median_rows(P_ev, w)

    if strat == "caruana_l1_asinh":
        tt = TargetTransform("asinh").fit(y_tr)
        w = fit_caruana_asinh_l1(P_tr, y_tr, n_steps=20, n_bags=12, init_top_k=3, max_weight=0.45, seed=seed)
        z_ev = np.column_stack([tt.transform(P_ev[:, j]) for j in range(m)]) @ w
        return w, "asinh_mean", tt, tt.inverse(z_ev)

    if strat == "simplex_l1_lam2":
        w = fit_simplex_huber_l2(P_tr, y_tr, lam=2.0, delta=0.25)
        return w, "mean", None, P_ev @ w

    if strat == "simplex_l1_lam6":
        w = fit_simplex_huber_l2(P_tr, y_tr, lam=6.0, delta=0.25)
        return w, "mean", None, P_ev @ w

    raise ValueError(f"Unknown strategy: {strat}")


def print_tail_breakdown(label, y_true, y_pred):
    ae = np.abs(y_true - y_pred)
    q25, q50, q75, q95 = np.quantile(y_true, [0.25, 0.50, 0.75, 0.95])
    segs = [
        ("Q1 [0-25%]", y_true <= q25),
        ("Q2 [25-50%]", (y_true > q25) & (y_true <= q50)),
        ("Q3 [50-75%]", (y_true > q50) & (y_true <= q75)),
        ("Q4 [75-95%]", (y_true > q75) & (y_true <= q95)),
        ("Tail [>95%]", y_true > q95),
    ]
    parts = []
    for name, mask in segs:
        if np.any(mask):
            share = 100.0 * float(np.sum(ae[mask])) / max(float(np.sum(ae)), 1e-12)
            parts.append(f"{name}: MAE={np.mean(ae[mask]):.2f} (n={int(np.sum(mask))}, err_share={share:.1f}%)")
    print(f"  {label} breakdown -> " + " | ".join(parts))


def main():
    t_global = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device, dev_msg = pick_device(max_used_mb=6144)
    print(f"=== Stacking pipeline start | device={device} ({dev_msg}) ===")
    if device == "cpu":
        print("WARNING: Falling back to CPU; using leaner TabPFN budget (n_est 4/8, 5 core TabPFN configs).")
        n_est_cv, n_est_refit = 4, 8
    else:
        n_est_cv, n_est_refit = 8, 16

    strategies = (
        "best_single",
        "top3_eq",
        "top5_eq",
        "top7_eq",
        "top3_med",
        "top5_med",
        "top5_asinh_eq",
        "caruana_l1",
        "caruana_l1_wmed",
        "caruana_l1_asinh",
        "simplex_l1_lam2",
        "simplex_l1_lam6",
    )

    all_model_maes = {}
    all_strat_maes = {s: [] for s in strategies}
    all_chosen_oof = []
    all_chosen_y = []
    fold_summaries = []

    for fold_k in range(N_OUTER_FOLDS):
        t_fold = time.time()
        print(f"\n-------------------- OUTER FOLD {fold_k} --------------------")
        X_tr_all, y_tr_all, X_te_all, test_ids, feat_cols = load_fold(fold_k)
        idx_map = split_feature_indices(feat_cols)
        print(
            f"Shapes: train={X_tr_all.shape}, test={X_te_all.shape} | "
            f"target min={y_tr_all.min():.2f}, med={np.median(y_tr_all):.2f}, "
            f"q95={np.quantile(y_tr_all, 0.95):.2f}, max={y_tr_all.max():.2f} | "
            f"blocks: mm={len(idx_map['mm'])}, med={len(idx_map['med'])}, "
            f"mpa={len(idx_map['mpa'])}, orb={len(idx_map['orb'])}, orbe={len(idx_map['orbe'])}"
        )

        inner_fid = make_stratified_folds(y_tr_all, n_splits=N_INNER_FOLDS, seed=BASE_SEED + fold_k)
        inner_splits = make_subfolds_from_ids(inner_fid)

        # Phase 1: Prepare each inner split bundle + nested-OOF features + non-TabPFN suite
        t_p1 = time.time()
        bundles = []
        nested_oofs = []
        oof_dict = {}

        for f_idx, (tr_idx, va_idx) in enumerate(inner_splits):
            b = prepare_split_bundle(X_tr_all[tr_idx], X_tr_all[va_idx], idx_map)
            bundles.append(b)
            n_oof_tr, n_oof_va = build_nested_oof_features(b, y_tr_all[tr_idx], seed=100 * fold_k + 10 * f_idx + 7)
            nested_oofs.append((n_oof_tr, n_oof_va))

            p_nt = fit_predict_non_tabpfn(b, y_tr_all[tr_idx], seed=1000 * fold_k + 100 * f_idx + 3)
            for m_name, m_pred in p_nt.items():
                if m_name not in oof_dict:
                    oof_dict[m_name] = np.empty(len(y_tr_all), dtype=np.float64)
                oof_dict[m_name][va_idx] = m_pred

        t_nt = time.time() - t_p1
        print(f"Non-TabPFN suite + nested-OOF done in {t_nt:.1f}s")

        # Phase 2: Screen 4 target transforms on TabPFN blk view (inner CV on train only)
        t_p2 = time.time()
        blk_transforms = ("raw", "asinh", "log_shift", "yeo_johnson") if device == "cuda" else ("raw", "asinh", "log_shift")
        for t_idx, tt_kind in enumerate(blk_transforms):
            m_name = f"tpfn_blk_{tt_kind}"
            oof_arr = np.empty(len(y_tr_all), dtype=np.float64)
            for f_idx, (tr_idx, va_idx) in enumerate(inner_splits):
                x_tr_v, x_va_v = bundles[f_idx]["views"]["blk"]
                oof_arr[va_idx] = run_tabpfn_median(
                    x_tr_v, y_tr_all[tr_idx], x_va_v, tt_kind,
                    device=device, n_estimators=n_est_cv,
                    seed=1000 * fold_k + 100 * f_idx + 10 + t_idx,
                )
            oof_dict[m_name] = oof_arr
            cleanup_memory(device)

        best_t = min(blk_transforms, key=lambda t: float(np.mean(np.abs(y_tr_all - oof_dict[f"tpfn_blk_{t}"]))))
        alt_t = "raw" if best_t != "raw" else "asinh"
        print(
            f"TabPFN target screen ({time.time() - t_p2:.1f}s) -> best_t={best_t} | "
            + ", ".join(f"{t}={np.mean(np.abs(y_tr_all - oof_dict[f'tpfn_blk_{t}'])):.3f}" for t in blk_transforms)
        )

        # Phase 3: Specialist multi-view & nested-OOF fused TabPFN v2 configs
        t_p3 = time.time()
        if device == "cuda":
            tpfn_specs = [
                ("tpfn_emb_best", "emb", best_t),
                ("tpfn_med_best", "med", best_t),
                ("tpfn_mpa_best", "mpa", best_t),
                ("tpfn_orb_best", "orb", best_t),
                ("tpfn_mm_best", "mm", best_t),
                ("tpfn_fused_best", "fused", best_t),
                ("tpfn_fused_alt", "fused", alt_t),
                ("tpfn_meta_best", "meta", best_t),
            ]
        else:
            tpfn_specs = [
                ("tpfn_fused_best", "fused", best_t),
                ("tpfn_meta_best", "meta", best_t),
            ]

        for s_idx, (m_name, view_key, tt_kind) in enumerate(tpfn_specs):
            oof_arr = np.empty(len(y_tr_all), dtype=np.float64)
            for f_idx, (tr_idx, va_idx) in enumerate(inner_splits):
                if view_key == "fused":
                    b_tr, b_va = bundles[f_idx]["views"]["fused_base"]
                    o_tr, o_va = nested_oofs[f_idx]
                    x_tr_v, x_va_v = build_fused_view(b_tr, b_va, o_tr, o_va, tt_kind, y_tr_all[tr_idx])
                elif view_key == "meta":
                    b_tr, b_va = bundles[f_idx]["views"]["meta_base"]
                    o_tr, o_va = nested_oofs[f_idx]
                    x_tr_v, x_va_v = build_fused_view(b_tr, b_va, o_tr, o_va, tt_kind, y_tr_all[tr_idx])
                else:
                    x_tr_v, x_va_v = bundles[f_idx]["views"][view_key]
                oof_arr[va_idx] = run_tabpfn_median(
                    x_tr_v, y_tr_all[tr_idx], x_va_v, tt_kind,
                    device=device, n_estimators=n_est_cv,
                    seed=1000 * fold_k + 100 * f_idx + 30 + s_idx,
                )
            oof_dict[m_name] = oof_arr
            cleanup_memory(device)

        print(f"TabPFN specialists + fused views done in {time.time() - t_p3:.1f}s")

        # Report inner-CV MAE for every candidate
        model_names = list(oof_dict.keys())
        model_maes = {m: float(np.mean(np.abs(y_tr_all - oof_dict[m]))) for m in model_names}
        for m, val in model_maes.items():
            all_model_maes.setdefault(m, []).append(val)

        print(f"Inner-CV MAE per candidate (fold {fold_k}):")
        for m in sorted(model_names, key=lambda x: model_maes[x]):
            print(f"  {m:22s}: {model_maes[m]:.3f}")

        # Phase 4: Honest nested LOIFO evaluation of ensemble aggregation strategies
        P_oof = np.column_stack([oof_dict[m] for m in model_names])
        strat_loifo_mae = {}
        strat_loifo_preds = {}
        for strat in strategies:
            pred_s = np.empty(len(y_tr_all), dtype=np.float64)
            for f_idx, (tr_idx, va_idx) in enumerate(inner_splits):
                _, _, _, p_va = fit_apply_strategy(
                    strat, P_oof[tr_idx], y_tr_all[tr_idx], P_oof[va_idx],
                    seed=500 * fold_k + 10 * f_idx + 11,
                )
                pred_s[va_idx] = p_va
            mae_s = float(np.mean(np.abs(y_tr_all - pred_s)))
            strat_loifo_mae[strat] = mae_s
            strat_loifo_preds[strat] = pred_s
            all_strat_maes[strat].append(mae_s)

        print(f"Nested LOIFO MAE per ensemble strategy (fold {fold_k}):")
        for s in sorted(strategies, key=lambda x: strat_loifo_mae[x]):
            print(f"  {s:20s}: {strat_loifo_mae[s]:.3f}")

        best_strat = min(strategies, key=lambda s: strat_loifo_mae[s])
        all_chosen_oof.append(strat_loifo_preds[best_strat])
        all_chosen_y.append(y_tr_all)
        print(f"Selected strategy (fold {fold_k}): {best_strat} (LOIFO MAE={strat_loifo_mae[best_strat]:.3f})")
        print_tail_breakdown(f"fold{fold_k} {best_strat}", y_tr_all, strat_loifo_preds[best_strat])

        # Compute final weights on all 5 inner-fold OOF rows (still train.parquet only)
        final_w, agg_mode, agg_tt, _ = fit_apply_strategy(
            best_strat, P_oof, y_tr_all, P_oof[:1], seed=BASE_SEED + 77 * fold_k
        )
        nz = [(model_names[j], float(final_w[j])) for j in range(len(model_names)) if final_w[j] > 1e-6]
        nz.sort(key=lambda kv: -kv[1])
        print("Final weights: " + ", ".join(f"{n}={w:.3f}" for n, w in nz))
        needed_models = {n for n, _ in nz}

        # Free inner bundles before full outer-fold refit
        del bundles, nested_oofs
        cleanup_memory(device)

        # Phase 5: Refit needed models on FULL fold train.parquet & predict test_X.parquet
        t_p5 = time.time()
        full_bundle = prepare_split_bundle(X_tr_all, X_te_all, idx_map)
        test_preds = fit_predict_non_tabpfn(full_bundle, y_tr_all, seed=BASE_SEED + 999 * fold_k)

        tpfn_lookup = {f"tpfn_blk_{t}": ("blk", t) for t in blk_transforms}
        for m_name, view_key, tt_kind in tpfn_specs:
            tpfn_lookup[m_name] = (view_key, tt_kind)

        needed_tpfn = [m for m in tpfn_lookup if m in needed_models]
        full_nested_oof = None
        if any(tpfn_lookup[m][0] in ("fused", "meta") for m in needed_tpfn):
            full_nested_oof = build_nested_oof_features(full_bundle, y_tr_all, seed=7000 + fold_k)

        for idx_r, m_name in enumerate(needed_tpfn):
            view_key, tt_kind = tpfn_lookup[m_name]
            if view_key == "fused":
                b_tr, b_te = full_bundle["views"]["fused_base"]
                o_tr, o_te = full_nested_oof
                x_tr_v, x_te_v = build_fused_view(b_tr, b_te, o_tr, o_te, tt_kind, y_tr_all)
            elif view_key == "meta":
                b_tr, b_te = full_bundle["views"]["meta_base"]
                o_tr, o_te = full_nested_oof
                x_tr_v, x_te_v = build_fused_view(b_tr, b_te, o_tr, o_te, tt_kind, y_tr_all)
            else:
                x_tr_v, x_te_v = full_bundle["views"][view_key]
            test_preds[m_name] = run_tabpfn_median(
                x_tr_v, y_tr_all, x_te_v, tt_kind,
                device=device, n_estimators=n_est_refit,
                seed=9000 + 50 * fold_k + idx_r,
            )
            cleanup_memory(device)

        # Combine final test prediction using exact selected strategy & weights
        P_te = np.column_stack([
            test_preds[m] if m in test_preds else np.zeros(len(test_ids), dtype=np.float64)
            for m in model_names
        ])
        if agg_mode == "mean":
            y_te_pred = P_te @ final_w
        elif agg_mode == "median":
            keep = final_w > 1e-6
            y_te_pred = np.median(P_te[:, keep], axis=1)
        elif agg_mode == "wmedian":
            y_te_pred = weighted_median_rows(P_te, final_w)
        elif agg_mode == "asinh_mean":
            z_te = np.column_stack([agg_tt.transform(P_te[:, j]) for j in range(len(model_names))]) @ final_w
            y_te_pred = agg_tt.inverse(z_te)
        else:
            raise ValueError(f"Unknown agg_mode: {agg_mode}")

        y_floor = 0.0 if np.min(y_tr_all) >= 0.0 else float(np.min(y_tr_all)) - max(25.0, abs(float(np.min(y_tr_all))) * 0.25)
        y_ceil = max(float(np.max(y_tr_all)) * 2.0, 2500.0)
        y_te_pred = np.clip(y_te_pred, y_floor, y_ceil)
        if not np.all(np.isfinite(y_te_pred)) or len(y_te_pred) != len(test_ids):
            raise RuntimeError(f"Invalid test predictions on fold {fold_k}")

        out_path = os.path.join(OUT_DIR, f"fold{fold_k}.csv")
        pd.DataFrame({"id": test_ids, "pred": y_te_pred}).to_csv(out_path, index=False)

        elapsed_fold = time.time() - t_fold
        print(
            f"Refit+predict done in {time.time() - t_p5:.1f}s | wrote {out_path} | "
            f"pred stats: min={y_te_pred.min():.2f}, med={np.median(y_te_pred):.2f}, "
            f"q90={np.quantile(y_te_pred, 0.90):.2f}, max={y_te_pred.max():.2f} | "
            f"fold elapsed={elapsed_fold:.1f}s"
        )
        fold_summaries.append((fold_k, best_t, best_strat, strat_loifo_mae[best_strat], elapsed_fold))

        del full_bundle, full_nested_oof
        cleanup_memory(device)

    print("\n==================== 5-FOLD SUMMARY (INNER CV ONLY) ====================")
    print("Mean inner-CV MAE across available folds (sorted):")
    for m, vals in sorted(all_model_maes.items(), key=lambda kv: float(np.mean(kv[1]))):
        print(f"  {m:22s}: {np.mean(vals):.3f}  (folds: {', '.join(f'{v:.2f}' for v in vals)})")

    print("\nMean nested LOIFO MAE per ensemble strategy across 5 folds (sorted):")
    for s in sorted(strategies, key=lambda k: float(np.mean(all_strat_maes[k]))):
        vals = all_strat_maes[s]
        print(f"  {s:20s}: {np.mean(vals):.3f}  (folds: {', '.join(f'{v:.2f}' for v in vals)})")

    print("\nPer-fold selected config:")
    sel_maes = []
    for fk, bt, bs, lm, ef in fold_summaries:
        sel_maes.append(lm)
        print(f"  fold{fk}: best_t={bt:11s} | strat={bs:18s} | LOIFO_MAE={lm:.3f} | time={ef:.1f}s")
    print(f"Mean selected nested-LOIFO MAE across 5 folds: {np.mean(sel_maes):.3f}")

    pooled_y = np.concatenate(all_chosen_y)
    pooled_p = np.concatenate(all_chosen_oof)
    print_tail_breakdown("POOLED 5-fold inner LOIFO", pooled_y, pooled_p)
    print(f"Total runtime: {(time.time() - t_global) / 60.0:.2f} min | outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
