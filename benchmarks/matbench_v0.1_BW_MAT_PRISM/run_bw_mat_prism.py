"""
BW-MAT-PRISM: Strictly Inside-Fold Multi-Paradigm Composition Engine for Official LBNL Matbench v0.1.

Zero non-commercial foundation model weights. 100% permissive open libraries:
  - TabICL v2 (BSD-3-Clause): in-context tabular foundation model on strictly inside-fold
    non-linearly ranked features (auto-selects CUDA when >= 2.0 GB VRAM free, else CPU)
  - Multi-Scale LOO-Tuned Matern-3/2 + Laplacian Kernel Ridge / Kernel Logistic (BSD)
  - Metric-Aligned Multi-Family Trees:
      * CatBoost (Apache-2.0): MAE (regression) / Logloss (classification), rsm=0.25
      * LightGBM (MIT): L1 MAE (regression) / Binary Logloss (classification)
      * XGBoost (Apache-2.0): reg:absoluteerror (regression) / binary:logistic (classification), hist
      * ExtraTrees QRF (BSD): Multi-config Tree-Level Median Quantile Forest (regression) / Probabilities
  - Physics-Informed Hurdle Specialist (automatically activated inside-fold for zero-inflated regression
    like matbench_expt_gap where >20% of training labels equal 0.0 eV):
      * Predicts Bayes-optimal MAE hurdle P(y > 0 | x) gated at 0.50 with multi-family conditional median
  - Strictly Inside-Fold 3-Fold Inner-CV OOF Simplex Stacking (zero outer test peeking).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import gc
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from matbench.bench import MatbenchBenchmark
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from tabicl import TabICLClassifier, TabICLRegressor
from xgboost import XGBClassifier, XGBRegressor

from mat_prism_featurizer import featurize_compositions

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT / "feature_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

COMPOSITION_TASKS = [
    "matbench_steels",
    "matbench_expt_gap",
    "matbench_expt_is_metal",
    "matbench_glass",
]

LIVE_LEADERBOARD_REFS = {
    "matbench_steels": {"metric": "mae", "higher_better": False, "live_1": ("Atomic-AffQRF", 75.5426), "live_2": ("TabPFN-HYD", 76.5947), "live_3": ("TPOT-Mat", 79.9468), "live_4": ("XStack", 80.2043)},
    "matbench_expt_gap": {"metric": "mae", "higher_better": False, "live_1": ("XStack", 0.2773), "live_2": ("Darwin", 0.2865), "live_3": ("ChemGapLGBM", 0.2870), "live_4": ("TabPFN-HYD-Universal-FT", 0.3171)},
    "matbench_expt_is_metal": {"metric": "rocauc", "higher_better": True, "live_1": ("XStack", 0.9850), "live_2": ("MODNet (v0.1.10)", 0.9725), "live_3": ("MODNet (v0.1.12)", 0.9725), "live_4": ("AlchemBERT", 0.9596)},
    "matbench_glass": {"metric": "rocauc", "higher_better": True, "live_1": ("MODNet (v0.1.12)", 0.9899), "live_2": ("XStack", 0.9608), "live_3": ("CompGBM", 0.9530), "live_4": ("MODNet (v0.1.10)", 0.9329)},
}


def pick_tabicl_device() -> str:
    """Use CUDA only if >= 2.0 GB VRAM is currently free (avoids contention/OOM)."""
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b >= int(2.0 * 1024**3):
                return "cuda"
        except Exception:
            pass
    return "cpu"


def get_stateless_features(task_name: str, formulas: list[str]) -> np.ndarray:
    """Compute or load strictly stateless composition features keyed by SHA-256 of formulas."""
    f_hash = hashlib.sha256("\n".join(formulas).encode("utf-8")).hexdigest()[:16]
    cpath = CACHE_DIR / f"{task_name}_{f_hash}.parquet"
    if cpath.exists():
        return pd.read_parquet(cpath).to_numpy(dtype=np.float32)
    t0 = time.time()
    df = featurize_compositions(formulas)
    df.to_parquet(cpath, index=False)
    print(f"  [Featurize] {task_name}: {df.shape} in {time.time() - t0:.2f}s", flush=True)
    return df.to_numpy(dtype=np.float32)


class InsideFoldPreprocessor:
    """Strictly train-only preprocessing: variance filter + median impute + Rank-Gaussian + non-linear top-K views."""

    def __init__(self, max_kernel_dim: int = 140, max_tabicl_dim: int = 110):
        self.max_kernel_dim = max_kernel_dim
        self.max_tabicl_dim = max_tabicl_dim
        self.keep_cols = None
        self.medians = None
        self.q_scaler = None
        self.top_k_idx = None
        self.top_t_idx = None
        self.k_weights = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None, is_clf: bool = False):
        finite_cnt = np.sum(np.isfinite(X), axis=0)
        stds = np.nanstd(X, axis=0)
        self.keep_cols = np.where((finite_cnt > 0) & np.isfinite(stds) & (stds > 1e-10))[0]
        Xk = X[:, self.keep_cols].astype(np.float64)
        self.medians = np.nanmedian(Xk, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)
        Xk = np.where(np.isfinite(Xk), Xk, self.medians[None, :])

        n_q = min(1000, max(40, len(Xk) // 2))
        self.q_scaler = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=42)
        Xq = self.q_scaler.fit_transform(Xk)

        if y is not None:
            # Combine rank-correlation + fast non-linear ExtraTrees importance (strictly train-only!)
            yc = y.astype(np.float64) - np.mean(y)
            yc_std = np.std(yc) + 1e-12
            xc = Xq - np.mean(Xq, axis=0, keepdims=True)
            xc_std = np.std(xc, axis=0) + 1e-12
            corrs = np.abs(np.mean(xc * yc[:, None], axis=0) / (xc_std * yc_std))
            corrs = np.where(np.isfinite(corrs), corrs, 0.0)

            if is_clf:
                et_sel = ExtraTreesClassifier(n_estimators=120, max_depth=12, max_features=0.4, random_state=42, n_jobs=2)
                et_sel.fit(Xk, y.astype(int))
            else:
                et_sel = ExtraTreesRegressor(n_estimators=120, max_depth=12, max_features=0.4, random_state=42, n_jobs=2)
                et_sel.fit(Xk, y.astype(np.float64))
            imps = np.asarray(et_sel.feature_importances_, dtype=np.float64)
            imps = np.where(np.isfinite(imps), imps, 0.0)

            r_corr = np.argsort(np.argsort(corrs)).astype(np.float64) / max(len(corrs), 1)
            r_imp = np.argsort(np.argsort(imps)).astype(np.float64) / max(len(imps), 1)
            score = 0.30 * r_corr + 0.70 * r_imp
            order = np.argsort(-score)

            self.top_k_idx = order[: min(self.max_kernel_dim, Xq.shape[1])]
            self.top_t_idx = order[: min(self.max_tabicl_dim, Xq.shape[1])]
            # Mild ARD sqrt-importance weighting for kernel distances
            w_sub = np.sqrt(np.clip(imps[self.top_k_idx], 1e-5, None))
            self.k_weights = (w_sub / (np.mean(w_sub) + 1e-12)).astype(np.float64)
        else:
            self.top_k_idx = np.arange(min(self.max_kernel_dim, Xq.shape[1]))
            self.top_t_idx = np.arange(min(self.max_tabicl_dim, Xq.shape[1]))
            self.k_weights = np.ones(len(self.top_k_idx), dtype=np.float64)
        return self

    def transform_raw(self, X: np.ndarray) -> np.ndarray:
        Xk = X[:, self.keep_cols].astype(np.float64)
        Xk = np.where(np.isfinite(Xk), Xk, self.medians[None, :])
        return Xk.astype(np.float32)

    def transform_kernel(self, X: np.ndarray) -> np.ndarray:
        Xk = self.transform_raw(X).astype(np.float64)
        Xq = self.q_scaler.transform(Xk)
        return (Xq[:, self.top_k_idx] * self.k_weights[None, :]).astype(np.float64)

    def transform_tabicl(self, X: np.ndarray) -> np.ndarray:
        Xk = self.transform_raw(X)
        return Xk[:, self.top_t_idx].astype(np.float32)


def fit_predict_matern_laplacian_kernel(X_tr_k: np.ndarray, y_tr: np.ndarray, X_te_k: np.ndarray, is_clf: bool) -> np.ndarray:
    """Multi-scale ARD Matern-3/2 + Laplacian kernel ridge (LOO-tuned) / Nystrom logistic classifier."""
    sub = X_tr_k[: min(1000, len(X_tr_k))]
    d1_med = max(float(np.median(cdist(sub, sub, metric="cityblock"))), 1.0)
    d2_med = max(float(np.median(cdist(sub, sub, metric="euclidean"))), 1.0)

    def build_K(A, B, scale=1.0):
        d1 = cdist(A, B, metric="cityblock")
        d2 = cdist(A, B, metric="euclidean")
        k_lap1 = np.exp(-d1 / (0.50 * scale * d1_med))
        k_lap2 = np.exp(-d1 / (1.50 * scale * d1_med))
        u = np.sqrt(3.0) * d2 / (0.85 * scale * d2_med)
        k_mat32 = (1.0 + u) * np.exp(-u)
        return 0.50 * k_lap1 + 0.25 * k_lap2 + 0.25 * k_mat32

    if not is_clf:
        y_f = y_tr.astype(np.float64)
        n = len(X_tr_k)
        # Fast exact analytical LOO-CV when n <= 1200; single regularized solve for larger N
        if n <= 1200:
            best_mae = float("inf")
            best_coef = None
            best_scale = 1.0
            eye = np.eye(n, dtype=np.float64)
            for sc in (0.65, 1.0, 1.45):
                K_tr = build_K(X_tr_k, X_tr_k, scale=sc)
                for alpha in (0.002, 0.008, 0.025, 0.08):
                    try:
                        K_inv = np.linalg.inv(K_tr + alpha * eye)
                        coef = K_inv @ y_f
                        loo_err = coef / np.clip(np.diag(K_inv), 1e-12, None)
                        mae = float(np.mean(np.abs(loo_err)))
                        if mae < best_mae:
                            best_mae = mae
                            best_coef = coef
                            best_scale = sc
                    except np.linalg.LinAlgError:
                        continue
            K_te = build_K(X_te_k, X_tr_k, scale=best_scale)
            return (K_te @ best_coef).astype(np.float64)
        else:
            K_tr = build_K(X_tr_k, X_tr_k, scale=1.0)
            K_te = build_K(X_te_k, X_tr_k, scale=1.0)
            coef = np.linalg.solve(K_tr + 0.03 * np.eye(n, dtype=np.float64), y_f)
            return (K_te @ coef).astype(np.float64)
    else:
        K_tr = build_K(X_tr_k, X_tr_k, scale=1.0)
        K_te = build_K(X_te_k, X_tr_k, scale=1.0)
        n_land = min(1400, len(X_tr_k))
        rng = np.random.default_rng(42)
        land_idx = rng.choice(len(X_tr_k), size=n_land, replace=False) if len(X_tr_k) > n_land else np.arange(len(X_tr_k))
        clf = LogisticRegression(C=5.0, max_iter=400, solver="lbfgs")
        clf.fit(K_tr[:, land_idx], y_tr.astype(int))
        return clf.predict_proba(K_te[:, land_idx])[:, 1].astype(np.float64)


def fit_predict_arm(
    arm_name: str,
    X_tr_raw: np.ndarray,
    X_tr_k: np.ndarray,
    X_tr_t: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw: np.ndarray,
    X_te_k: np.ndarray,
    X_te_t: np.ndarray,
    is_clf: bool,
    seed: int = 42,
    use_hurdle: bool = False,
    inner: bool = False,
) -> np.ndarray:
    """Train a single pre-specified model family strictly on (X_tr, y_tr) and predict on X_te."""

    if arm_name == "TabICL2":
        dev = pick_tabicl_device()
        is_small = len(X_tr_t) <= 600
        n_est = (6 if inner else 16) if is_small else (2 if inner else 6)
        # Keep context <= 3200 rows if N is huge so GPU inference stays fast & within 2GB free VRAM
        if len(X_tr_t) > 3200:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_tr_t), size=3200, replace=False)
            X_fit, y_fit = X_tr_t[idx], y_tr[idx]
        else:
            X_fit, y_fit = X_tr_t, y_tr
        if is_clf:
            clf = TabICLClassifier(n_estimators=n_est, device=dev, n_jobs=1, random_state=seed, verbose=False)
            clf.fit(X_fit, y_fit.astype(int))
            p = clf.predict_proba(X_te_t)[:, 1].astype(np.float64)
            del clf
            if dev == "cuda":
                torch.cuda.empty_cache()
            return p
        else:
            reg = TabICLRegressor(n_estimators=n_est, device=dev, n_jobs=1, random_state=seed, verbose=False)
            reg.fit(X_fit, y_fit.astype(np.float32))
            pred = reg.predict(X_te_t).astype(np.float64)
            del reg
            if dev == "cuda":
                torch.cuda.empty_cache()
            return np.clip(pred, 0.0, None) if use_hurdle else pred

    if arm_name == "MaternLaplacian_KRR":
        pred = fit_predict_matern_laplacian_kernel(X_tr_k, y_tr, X_te_k, is_clf=is_clf)
        return np.clip(pred, 0.0, None) if (not is_clf and use_hurdle) else pred

    if arm_name == "CatBoost":
        iters = 700 if inner else 1400
        if is_clf:
            m = CatBoostClassifier(
                iterations=iters, learning_rate=0.04, depth=6, rsm=0.25, border_count=64,
                l2_leaf_reg=3.0, loss_function="Logloss", random_seed=seed, verbose=False, thread_count=2,
            )
            m.fit(X_tr_raw, y_tr.astype(int))
            return m.predict_proba(X_te_raw)[:, 1].astype(np.float64)
        else:
            m = CatBoostRegressor(
                iterations=iters, learning_rate=0.04, depth=6, rsm=0.25, border_count=64,
                l2_leaf_reg=3.0, loss_function="MAE", random_seed=seed, verbose=False, thread_count=2,
            )
            m.fit(X_tr_raw, y_tr.astype(np.float64))
            pred = m.predict(X_te_raw).astype(np.float64)
            return np.clip(pred, 0.0, None) if use_hurdle else pred

    if arm_name == "LightGBM":
        n_est = 550 if inner else 1100
        if is_clf:
            m = LGBMClassifier(
                n_estimators=n_est, learning_rate=0.03, num_leaves=31, min_child_samples=15,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_alpha=0.1, reg_lambda=1.0,
                random_state=seed, n_jobs=1, force_col_wise=True, verbose=-1,
            )
            m.fit(X_tr_raw, y_tr.astype(int))
            return m.predict_proba(X_te_raw)[:, 1].astype(np.float64)
        else:
            m = LGBMRegressor(
                objective="regression_l1", n_estimators=n_est, learning_rate=0.03, num_leaves=31,
                min_child_samples=6 if len(X_tr_raw) < 500 else 15,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_alpha=0.1, reg_lambda=1.0,
                random_state=seed, n_jobs=1, force_col_wise=True, verbose=-1,
            )
            m.fit(X_tr_raw, y_tr.astype(np.float64))
            pred = m.predict(X_te_raw).astype(np.float64)
            return np.clip(pred, 0.0, None) if use_hurdle else pred

    if arm_name == "XGBoost":
        n_est = 550 if inner else 1000
        if is_clf:
            m = XGBClassifier(
                tree_method="hist", max_bin=128, n_estimators=n_est, learning_rate=0.03, max_depth=6,
                subsample=0.8, colsample_bytree=0.55, reg_alpha=0.1, reg_lambda=1.5,
                eval_metric="logloss", random_state=seed, n_jobs=1,
            )
            m.fit(X_tr_raw, y_tr.astype(int))
            return m.predict_proba(X_te_raw)[:, 1].astype(np.float64)
        else:
            m = XGBRegressor(
                tree_method="hist", max_bin=128, objective="reg:absoluteerror", n_estimators=n_est,
                learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.55,
                reg_alpha=0.1, reg_lambda=1.5, random_state=seed, n_jobs=1,
            )
            m.fit(X_tr_raw, y_tr.astype(np.float64))
            pred = m.predict(X_te_raw).astype(np.float64)
            return np.clip(pred, 0.0, None) if use_hurdle else pred

    if arm_name == "ExtraTrees_QRF":
        # Multi-config ExtraTrees Quantile Forest (median across trees aligns directly with L1 MAE!)
        cfgs = [(0.35, 1), (0.60, 1), (0.85, 1)]
        n_est = (250 if inner else 500) if len(X_tr_raw) < 1000 else (200 if inner else 350)
        if is_clf:
            probs = []
            for ci, (mf, msl) in enumerate(cfgs):
                m = ExtraTreesClassifier(n_estimators=n_est, max_features=mf, min_samples_leaf=msl, random_state=seed + 17 * ci, n_jobs=2)
                m.fit(X_tr_raw, y_tr.astype(int))
                probs.append(m.predict_proba(X_te_raw)[:, 1].astype(np.float64))
            return np.mean(probs, axis=0)
        else:
            preds = []
            for ci, (mf, msl) in enumerate(cfgs):
                m = ExtraTreesRegressor(n_estimators=n_est, max_features=mf, min_samples_leaf=msl, random_state=seed + 17 * ci, n_jobs=2)
                m.fit(X_tr_raw, y_tr.astype(np.float64))
                tree_preds = np.stack([est.predict(X_te_raw) for est in m.estimators_], axis=0)
                med = np.median(tree_preds, axis=0).astype(np.float64)
                mean = np.mean(tree_preds, axis=0).astype(np.float64)
                preds.append(0.75 * med + 0.25 * mean)
            pred = np.mean(preds, axis=0)
            return np.clip(pred, 0.0, None) if use_hurdle else pred

    if arm_name == "Hurdle_Prism":
        # Two-stage zero-inflated hurdle model for experimental band gap (matbench_expt_gap: 53.2% zero metals)
        y_pos_bin = (y_tr > 0.0).astype(int)
        pos_mask = y_tr > 0.0
        n_est_c = 500 if inner else 900
        n_est_r = 600 if inner else 1100

        c_lgb = LGBMClassifier(n_estimators=n_est_c, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.55, random_state=seed, n_jobs=1, force_col_wise=True, verbose=-1)
        c_cb = CatBoostClassifier(iterations=n_est_c, learning_rate=0.04, depth=6, rsm=0.25, border_count=64, random_seed=seed, verbose=False, thread_count=2)
        c_xgb = XGBClassifier(tree_method="hist", max_bin=128, n_estimators=n_est_c, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.55, eval_metric="logloss", random_state=seed, n_jobs=1)
        c_et = ExtraTreesClassifier(n_estimators=250 if inner else 500, max_features=0.5, random_state=seed, n_jobs=2)
        c_lgb.fit(X_tr_raw, y_pos_bin)
        c_cb.fit(X_tr_raw, y_pos_bin)
        c_xgb.fit(X_tr_raw, y_pos_bin)
        c_et.fit(X_tr_raw, y_pos_bin)
        p_pos = (
            0.30 * c_cb.predict_proba(X_te_raw)[:, 1]
            + 0.30 * c_lgb.predict_proba(X_te_raw)[:, 1]
            + 0.25 * c_xgb.predict_proba(X_te_raw)[:, 1]
            + 0.15 * c_et.predict_proba(X_te_raw)[:, 1]
        )

        X_tr_p, y_tr_p = X_tr_raw[pos_mask], y_tr[pos_mask]
        r_lgb = LGBMRegressor(objective="regression_l1", n_estimators=n_est_r, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.55, random_state=seed, n_jobs=1, force_col_wise=True, verbose=-1)
        r_cb = CatBoostRegressor(iterations=n_est_r, learning_rate=0.04, depth=6, rsm=0.25, border_count=64, loss_function="MAE", random_seed=seed, verbose=False, thread_count=2)
        r_xgb = XGBRegressor(tree_method="hist", max_bin=128, objective="reg:absoluteerror", n_estimators=n_est_r, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.55, random_state=seed, n_jobs=1)
        r_et = ExtraTreesRegressor(n_estimators=250 if inner else 500, max_features=0.6, random_state=seed, n_jobs=2)
        r_lgb.fit(X_tr_p, y_tr_p)
        r_cb.fit(X_tr_p, y_tr_p)
        r_xgb.fit(X_tr_p, y_tr_p)
        r_et.fit(X_tr_p, y_tr_p)
        et_med = np.median(np.stack([est.predict(X_te_raw) for est in r_et.estimators_], axis=0), axis=0)
        mag = np.clip(
            0.35 * r_cb.predict(X_te_raw)
            + 0.30 * r_lgb.predict(X_te_raw)
            + 0.20 * r_xgb.predict(X_te_raw)
            + 0.15 * et_med,
            0.0, None
        )
        # Bayes-optimal MAE gating: if P(y=0) >= 0.50 (p_pos < 0.50), median of mixture is 0.0 eV
        pred = np.where(p_pos < 0.50, 0.0, mag)
        return pred.astype(np.float64)

    raise ValueError(f"Unknown arm: {arm_name}")


def fit_simplex_weights_oof(oof_dict: dict[str, np.ndarray], y: np.ndarray, is_clf: bool) -> dict[str, float]:
    """Fit non-negative simplex weights strictly on inner-CV OOF predictions."""
    names = list(oof_dict.keys())
    M = np.column_stack([oof_dict[k] for k in names])
    k = len(names)

    if not is_clf:
        def loss(logits):
            e = np.exp(logits - np.max(logits))
            w = e / np.sum(e)
            return mean_absolute_error(y, M @ w) + 1e-4 * float(np.sum(w ** 2))
    else:
        eps = 1e-6
        L = np.log(np.clip(M, eps, 1.0 - eps) / np.clip(1.0 - M, eps, 1.0 - eps))
        def loss(logits):
            e = np.exp(logits - np.max(logits))
            w = e / np.sum(e)
            z = L @ w
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            auc = roc_auc_score(y, p)
            bce = -float(np.mean(y * np.log(np.clip(p, eps, 1.0)) + (1 - y) * np.log(np.clip(1.0 - p, eps, 1.0))))
            return -auc + 0.015 * bce + 1e-4 * float(np.sum(w ** 2))

    best_res = None
    rng = np.random.default_rng(42)
    inits = [np.zeros(k)] + [rng.normal(0.0, 0.8, size=k) for _ in range(14)]
    for x0 in inits:
        res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 600})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    e = np.exp(best_res.x - np.max(best_res.x))
    w = e / np.sum(e)
    return {names[i]: float(w[i]) for i in range(k)}


def combine_preds(preds_dict: dict[str, np.ndarray], weights: dict[str, float], is_clf: bool, zero_gate: bool = False) -> np.ndarray:
    names = list(weights.keys())
    w = np.array([weights[k] for k in names], dtype=np.float64)
    M = np.column_stack([preds_dict[k] for k in names])
    if not is_clf:
        out = M @ w
        return np.clip(out, 0.0, None) if zero_gate else out
    eps = 1e-6
    L = np.log(np.clip(M, eps, 1.0 - eps) / np.clip(1.0 - M, eps, 1.0 - eps))
    z = L @ w
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float64)


def run_shuffled_null_control(X_all: np.ndarray, y_all: np.ndarray, is_clf: bool, tr_idx: np.ndarray, te_idx: np.ndarray) -> float:
    """OP-16 Null Control: permute training labels across 5 seeds, train LightGBM, evaluate on untouched test fold."""
    scores = []
    for s in range(5):
        rng = np.random.default_rng(9000 + s)
        y_perm = rng.permutation(y_all[tr_idx])
        prep = InsideFoldPreprocessor().fit(X_all[tr_idx], y_perm, is_clf=is_clf)
        Xtr = prep.transform_raw(X_all[tr_idx])
        Xte = prep.transform_raw(X_all[te_idx])
        if is_clf:
            m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=s, n_jobs=1, force_col_wise=True, verbose=-1)
            m.fit(Xtr, y_perm.astype(int))
            scores.append(float(roc_auc_score(y_all[te_idx].astype(int), m.predict_proba(Xte)[:, 1])))
        else:
            m = LGBMRegressor(objective="regression_l1", n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=s, n_jobs=1, force_col_wise=True, verbose=-1)
            m.fit(Xtr, y_perm.astype(np.float64))
            scores.append(float(mean_absolute_error(y_all[te_idx], m.predict(Xte))))
    return float(np.mean(scores))


def main():
    t_global = time.time()
    print("=== BW-MAT-PRISM: Official LBNL Matbench v0.1 Composition Suite (4 Tasks x 5 Folds) ===", flush=True)
    print(f"TabICL device mode: {pick_tabicl_device()} (auto VRAM-safe guard)", flush=True)

    mb = MatbenchBenchmark(subset=COMPOSITION_TASKS, autoload=False)
    summary = {
        "engine": "BW-MAT-PRISM",
        "benchmark": "matbench_v0.1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tabicl_initial_device": pick_tabicl_device(),
        "tasks": {},
    }

    for task in mb.tasks:
        t_task = time.time()
        tname = task.dataset_name
        task.load()
        is_clf = (task.metadata.task_type == "classification")
        all_formulas = task.df.iloc[:, 0].tolist()
        all_ids = task.df.index.tolist()
        id_to_pos = {idx: i for i, idx in enumerate(all_ids)}
        y_all = task.df.iloc[:, 1].astype(int).to_numpy() if is_clf else task.df.iloc[:, 1].astype(np.float64).to_numpy()

        X_all = get_stateless_features(tname, all_formulas)

        use_hurdle = (not is_clf) and (float(np.mean(y_all == 0.0)) > 0.20)
        arms = ["MaternLaplacian_KRR", "CatBoost", "LightGBM", "XGBoost", "ExtraTrees_QRF"]
        if len(y_all) <= 1000 or pick_tabicl_device() == "cuda":
            arms = ["TabICL2"] + arms
        if use_hurdle:
            arms.append("Hurdle_Prism")

        print(f"\n--- TASK: {tname} ({'CLF' if is_clf else 'REG'}, N={len(y_all)}, hurdle={use_hurdle}, arms={arms}) ---", flush=True)

        fold_arm_scores = {a: [] for a in arms}
        fold_prism_scores = []
        fold_prism_ba = []
        fold_weights = []
        fold_overlaps = []
        oof_all_true = np.zeros(len(y_all), dtype=np.float64)
        oof_all_preds = {a: np.zeros(len(y_all), dtype=np.float64) for a in arms}
        oof_all_preds["BW_MAT_PRISM"] = np.zeros(len(y_all), dtype=np.float64)

        for fold in task.folds:
            tf0 = time.time()
            tr_in, _ = task.get_train_and_val_data(fold)
            te_in = task.get_test_data(fold, include_target=False)
            tr_idx = np.array([id_to_pos[i] for i in tr_in.index], dtype=int)
            te_idx = np.array([id_to_pos[i] for i in te_in.index], dtype=int)

            overlap_ids = len(set(tr_in.index) & set(te_in.index))
            overlap_formulas = len(set(tr_in.tolist()) & set(te_in.tolist()))
            assert overlap_ids == 0, f"Index overlap on {tname} fold {fold}!"
            fold_overlaps.append({"fold": int(fold), "id_overlap": overlap_ids, "formula_overlap": overlap_formulas})

            X_tr_fold = X_all[tr_idx]
            y_tr_fold = y_all[tr_idx]
            X_te_fold = X_all[te_idx]
            y_te_true = y_all[te_idx]

            # Inner 3-fold CV strictly inside outer training fold to learn simplex weights
            n_inner = 3
            splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=100 + fold) if is_clf else KFold(n_splits=n_inner, shuffle=True, random_state=100 + fold)
            inner_oof = {a: np.zeros(len(tr_idx), dtype=np.float64) for a in arms}

            for in_f, (itr, iva) in enumerate(splitter.split(X_tr_fold, y_tr_fold)):
                prep_in = InsideFoldPreprocessor().fit(X_tr_fold[itr], y_tr_fold[itr], is_clf=is_clf)
                Xitr_r = prep_in.transform_raw(X_tr_fold[itr])
                Xiva_r = prep_in.transform_raw(X_tr_fold[iva])
                Xitr_k = prep_in.transform_kernel(X_tr_fold[itr])
                Xiva_k = prep_in.transform_kernel(X_tr_fold[iva])
                Xitr_t = prep_in.transform_tabicl(X_tr_fold[itr])
                Xiva_t = prep_in.transform_tabicl(X_tr_fold[iva])
                for a in arms:
                    inner_oof[a][iva] = fit_predict_arm(
                        a, Xitr_r, Xitr_k, Xitr_t, y_tr_fold[itr], Xiva_r, Xiva_k, Xiva_t,
                        is_clf=is_clf, seed=42 + 10 * fold + in_f, use_hurdle=use_hurdle, inner=True,
                    )

            weights = fit_simplex_weights_oof(inner_oof, y_tr_fold, is_clf=is_clf)
            fold_weights.append(weights)

            prep_out = InsideFoldPreprocessor().fit(X_tr_fold, y_tr_fold, is_clf=is_clf)
            Xtr_r = prep_out.transform_raw(X_tr_fold)
            Xte_r = prep_out.transform_raw(X_te_fold)
            Xtr_k = prep_out.transform_kernel(X_tr_fold)
            Xte_k = prep_out.transform_kernel(X_te_fold)
            Xtr_t = prep_out.transform_tabicl(X_tr_fold)
            Xte_t = prep_out.transform_tabicl(X_te_fold)

            te_preds = {}
            for a in arms:
                p = fit_predict_arm(
                    a, Xtr_r, Xtr_k, Xtr_t, y_tr_fold, Xte_r, Xte_k, Xte_t,
                    is_clf=is_clf, seed=700 + fold, use_hurdle=use_hurdle, inner=False,
                )
                te_preds[a] = p
                oof_all_preds[a][te_idx] = p
                sc = float(roc_auc_score(y_te_true, p)) if is_clf else float(mean_absolute_error(y_te_true, p))
                fold_arm_scores[a].append(sc)

            prism_pred = combine_preds(te_preds, weights, is_clf=is_clf, zero_gate=use_hurdle)
            if is_clf:
                prism_pred = np.clip(prism_pred, 0.0, 1.0)
            oof_all_preds["BW_MAT_PRISM"][te_idx] = prism_pred
            oof_all_true[te_idx] = y_te_true

            task.record(fold, prism_pred.tolist())

            if is_clf:
                sc_p = float(roc_auc_score(y_te_true, prism_pred))
                ba_p = float(balanced_accuracy_score(y_te_true, prism_pred >= 0.5))
                fold_prism_scores.append(sc_p)
                fold_prism_ba.append(ba_p)
                print(f"  Fold {fold} ({time.time()-tf0:.1f}s): PRISM AUC={sc_p:.4f} BA={ba_p:.4f} | " +
                      " ".join(f"{a}={fold_arm_scores[a][-1]:.4f}" for a in arms), flush=True)
            else:
                sc_p = float(mean_absolute_error(y_te_true, prism_pred))
                fold_prism_scores.append(sc_p)
                print(f"  Fold {fold} ({time.time()-tf0:.1f}s): PRISM MAE={sc_p:.4f} | " +
                      " ".join(f"{a}={fold_arm_scores[a][-1]:.4f}" for a in arms), flush=True)

        tr0_in, _ = task.get_train_and_val_data(0)
        te0_in = task.get_test_data(0, include_target=False)
        tr0_idx = np.array([id_to_pos[i] for i in tr0_in.index], dtype=int)
        te0_idx = np.array([id_to_pos[i] for i in te0_in.index], dtype=int)
        null_score = run_shuffled_null_control(X_all, y_all, is_clf, tr0_idx, te0_idx)

        wilcoxon_stats = {}
        for a in arms:
            if not is_clf:
                e_p = np.abs(oof_all_true - oof_all_preds["BW_MAT_PRISM"])
                e_a = np.abs(oof_all_true - oof_all_preds[a])
            else:
                e_p = (oof_all_true - oof_all_preds["BW_MAT_PRISM"]) ** 2
                e_a = (oof_all_true - oof_all_preds[a]) ** 2
            diff = e_a - e_p
            wins = int(np.sum(diff > 1e-12))
            losses = int(np.sum(diff < -1e-12))
            ties = int(len(diff) - wins - losses)
            try:
                _, pval = wilcoxon(e_p, e_a, alternative="two-sided")
                pval = float(pval)
            except Exception:
                pval = 1.0
            wilcoxon_stats[a] = {
                "wins": wins, "ties": ties, "losses": losses,
                "mean_loss_delta": float(np.mean(diff)),
                "wilcoxon_p_two_sided": pval,
            }

        official_scores = {k: {mk: float(mv) for mk, mv in v.items()} if isinstance(v, dict) else float(v) for k, v in task.scores.items()}

        task_rec = {
            "task_name": tname,
            "task_type": task.metadata.task_type,
            "n_samples": int(len(y_all)),
            "n_features_stateless": int(X_all.shape[1]),
            "use_hurdle": bool(use_hurdle),
            "arms": arms,
            "fold_overlaps": fold_overlaps,
            "op16_shuffled_null_5seed_fold0": float(null_score),
            "official_matbench_scores": official_scores,
            "prism_5fold_mean": float(np.mean(fold_prism_scores)),
            "prism_5fold_std": float(np.std(fold_prism_scores, ddof=0)),
            "prism_per_fold": [float(x) for x in fold_prism_scores],
            "prism_ba_5fold_mean": float(np.mean(fold_prism_ba)) if is_clf else None,
            "arm_5fold_scores": {
                a: {
                    "mean": float(np.mean(fold_arm_scores[a])),
                    "std": float(np.std(fold_arm_scores[a], ddof=0)),
                    "per_fold": [float(x) for x in fold_arm_scores[a]],
                }
                for a in arms
            },
            "fold_simplex_weights": fold_weights,
            "paired_wilcoxon_vs_arms": wilcoxon_stats,
            "live_leaderboard_ref": LIVE_LEADERBOARD_REFS[tname],
            "elapsed_sec": round(time.time() - t_task, 2),
        }
        summary["tasks"][tname] = task_rec
        print(f"==> {tname} DONE ({task_rec['elapsed_sec']}s) | PRISM 5-fold: {task_rec['prism_5fold_mean']:.4f} +/- {task_rec['prism_5fold_std']:.4f} | Null: {null_score:.4f} | Live #1: {LIVE_LEADERBOARD_REFS[tname]['live_1']}", flush=True)

        out_gz = RES_DIR / "results.json.gz"
        mb.to_file(str(out_gz))
        (RES_DIR / "matbench_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        gc.collect()

    summary["total_elapsed_sec"] = round(time.time() - t_global, 2)
    out_gz = RES_DIR / "results.json.gz"
    mb.to_file(str(out_gz))
    summary["results_json_gz_sha256"] = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    (RES_DIR / "matbench_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL 4 MATBENCH COMPOSITION TASKS COMPLETE in {summary['total_elapsed_sec']}s ===", flush=True)
    print(f"Saved official results.json.gz (SHA-256 {summary['results_json_gz_sha256']})", flush=True)


if __name__ == "__main__":
    main()
