"""Matbench v0.1 `matbench_expt_gap` evaluation (per-fold independent nested 5-fold CV).

Note: The hurdle classifier inside `SimPhysHurdleRegressor` is fitted strictly on
the binary indicator `y_train > 0` derived from the current training fold's
band-gap labels. No labels, models, or predictions are transferred from
`matbench_expt_is_metal`.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from simphys.core import SimPhysHurdleRegressor, SimPhysRegressor
from simphys.domains.electronic import InorganicElectronicFeaturizer

# Ordered from simplest to richest for tie-breaking (within tie_tol)
CANDIDATES: List[Dict[str, Any]] = [
    {"name": "E157_direct", "use_hurdle": False},
    {"name": "E157_hurdle", "use_hurdle": True},
]


def _pick_best_lower(
    scores: Dict[str, float],
    ordered_names: List[str],
    tie_tol: float = 1e-4,
) -> Tuple[str, str]:
    best_val = min(scores[n] for n in ordered_names)
    for name in ordered_names:
        if scores[name] - best_val <= tie_tol:
            if scores[name] == best_val:
                return name, f"lowest inner-CV MAE ({scores[name]:.5f} eV)"
            return (
                name,
                f"simpler candidate within tie_tol={tie_tol:.0e} of best ({scores[name]:.5f} vs {best_val:.5f} eV)",
            )
    top_name = min(ordered_names, key=lambda n: scores[n])
    return top_name, f"lowest inner-CV MAE ({scores[top_name]:.5f} eV)"


def _fit_predict_candidate(
    cand: Dict[str, Any],
    X_tr,
    y_tr: np.ndarray,
    X_te,
    *,
    device: str,
    n_estimators: int,
    seed: int,
) -> np.ndarray:
    if cand["use_hurdle"]:
        model = SimPhysHurdleRegressor(
            device=device,
            n_estimators=n_estimators,
            use_dual_scale=True,
            batch_size=4,
            random_state=seed,
        )
        return np.clip(model.fit_predict(X_tr, y_tr, X_te), 0.0, None)
    model = SimPhysRegressor(
        device=device,
        n_estimators=n_estimators,
        output_type="median",
        use_dual_scale=True,
        batch_size=4,
        random_state=seed,
    )
    return np.clip(model.fit_predict(X_tr, y_tr, X_te), 0.0, None)


def _select_candidate_inner_cv(
    train_formulas: List[str],
    y_train: np.ndarray,
    *,
    fold_idx: int,
    device: str,
    inner_n_estimators: int,
    inner_splits: int = 5,
    tie_tol: float = 1e-4,
) -> Tuple[Dict[str, Any], Dict[str, float], str, float]:
    """Run inner 5-fold CV strictly inside the outer training partition."""
    t0 = time.perf_counter()
    kf = KFold(n_splits=inner_splits, shuffle=True, random_state=100 + fold_idx)
    splits = list(kf.split(train_formulas))

    frames: List[Tuple[Any, Any]] = []
    for itr, iva in splits:
        f_tr = [train_formulas[i] for i in itr]
        f_va = [train_formulas[i] for i in iva]
        feat = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=True)
        frames.append((feat.fit_transform(f_tr), feat.transform(f_va)))

    inner_scores: Dict[str, float] = {}
    for cand in CANDIDATES:
        oof = np.zeros(len(y_train), dtype=np.float64)
        for k, (itr, iva) in enumerate(splits):
            X_itr, X_iva = frames[k]
            oof[iva] = _fit_predict_candidate(
                cand,
                X_itr,
                y_train[itr],
                X_iva,
                device=device,
                n_estimators=inner_n_estimators,
                seed=1000 + 10 * fold_idx + k,
            )
        inner_scores[cand["name"]] = float(mean_absolute_error(y_train, oof))

    ordered_names = [c["name"] for c in CANDIDATES]
    chosen_name, reason = _pick_best_lower(inner_scores, ordered_names, tie_tol=tie_tol)
    chosen_cfg = next(c for c in CANDIDATES if c["name"] == chosen_name)
    return chosen_cfg, inner_scores, reason, float(time.perf_counter() - t0)


def run_expt_gap(
    task,
    *,
    device: str = "cuda",
    n_estimators: int = 32,
    inner_n_estimators: int = 8,
) -> Dict[str, Any]:
    """Evaluate SimPhys on all 5 official folds of `matbench_expt_gap`."""
    t0 = time.perf_counter()
    for fold in task.folds:
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)

        tr_formulas = tr_in.astype(str).tolist()
        te_formulas = te_in.astype(str).tolist()
        y_tr = tr_out.to_numpy(dtype=float)

        chosen, inner_scores, reason, sel_s = _select_candidate_inner_cv(
            tr_formulas,
            y_tr,
            fold_idx=fold,
            device=device,
            inner_n_estimators=inner_n_estimators,
        )

        tf = time.perf_counter()
        feat = InorganicElectronicFeaturizer(include_wt=True, include_descriptors=True)
        X_tr = feat.fit_transform(tr_formulas)
        X_te = feat.transform(te_formulas)

        preds = _fit_predict_candidate(
            chosen,
            X_tr,
            y_tr,
            X_te,
            device=device,
            n_estimators=n_estimators,
            seed=42 + fold,
        )
        fit_s = float(time.perf_counter() - tf)

        algo_tag = (
            "SimPhysHurdleRegressor (L1 Bayes-median hurdle)"
            if chosen["use_hurdle"]
            else "SimPhysRegressor (dual-scale median)"
        )
        task.record(
            fold,
            [float(v) for v in preds],
            params={
                "protocol": "per_fold_nested_5fold_cv",
                "backbone": "TabICLv2 (tabicl-classifier/regressor-v2-20260212.ckpt)",
                "estimator": algo_tag,
                "n_estimators": int(n_estimators),
                "inner_n_estimators": int(inner_n_estimators),
                "use_dual_scale": True,
                "selected_candidate": chosen["name"],
                "use_hurdle": chosen["use_hurdle"],
                "include_descriptors": True,
                "inner_cv_scores": inner_scores,
                "selection_reason": reason,
                "nested_selection_seconds": sel_s,
                "final_fit_predict_seconds": fit_s,
                "n_features": int(X_tr.shape[1]),
                "random_state": 42 + fold,
            },
        )
        fold_key = task.folds_map[fold]
        fs = task.results[fold_key]["scores"]
        print(
            f"  [matbench_expt_gap | sel={chosen['name']:11s}] fold {fold}: "
            f"MAE={fs['mae']:.4f} eV | RMSE={fs['rmse']:.4f} | "
            f"MaxErr={fs['max_error']:.4f} (sel={sel_s:.1f}s + fit={fit_s:.1f}s)",
            flush=True,
        )

    return {
        "task": "matbench_expt_gap",
        "protocol": "per_fold_nested_5fold_cv",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "scores": task.scores,
    }
