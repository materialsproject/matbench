"""Matbench v0.1 `matbench_glass` evaluation (per-fold independent nested 5-fold CV)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from simphys.core import SimPhysClassifier
from simphys.domains.amorphous import AmorphousFeaturizer

# Ordered from simplest to richest for tie-breaking (within tie_tol)
CANDIDATES: List[Dict[str, Any]] = [
    {"name": "G117_phys_only", "include_fractions": False, "include_wt": False},
    {"name": "G117_at", "include_fractions": True, "include_wt": False},
    {"name": "G117_atwt", "include_fractions": True, "include_wt": True},
]


def _pick_best_higher(
    scores: Dict[str, float],
    ordered_names: List[str],
    tie_tol: float = 1e-4,
) -> Tuple[str, str]:
    best_val = max(scores[n] for n in ordered_names)
    for name in ordered_names:
        if best_val - scores[name] <= tie_tol:
            if scores[name] == best_val:
                return name, f"highest inner-CV ROC-AUC ({scores[name]:.5f})"
            return (
                name,
                f"simpler candidate within tie_tol={tie_tol:.0e} of best ({scores[name]:.5f} vs {best_val:.5f})",
            )
    top_name = max(ordered_names, key=lambda n: scores[n])
    return top_name, f"highest inner-CV ROC-AUC ({scores[top_name]:.5f})"


def _select_candidate_inner_cv(
    train_formulas: List[str],
    y_train: np.ndarray,
    *,
    fold_idx: int,
    device: str,
    inner_n_estimators: int,
    softmax_temperature: float,
    inner_splits: int = 5,
    tie_tol: float = 1e-4,
) -> Tuple[Dict[str, Any], Dict[str, float], str, float]:
    """Run inner 5-fold stratified CV strictly inside the outer training partition."""
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=100 + fold_idx)
    splits = list(skf.split(train_formulas, y_train))

    inner_scores: Dict[str, float] = {}
    for cand in CANDIDATES:
        oof = np.zeros(len(y_train), dtype=np.float64)
        for k, (itr, iva) in enumerate(splits):
            f_tr = [train_formulas[i] for i in itr]
            f_va = [train_formulas[i] for i in iva]
            feat = AmorphousFeaturizer(
                include_fractions=cand["include_fractions"],
                include_wt=cand["include_wt"],
                include_descriptors=True,
            )
            X_itr = feat.fit_transform(f_tr)
            X_iva = feat.transform(f_va)
            clf = SimPhysClassifier(
                device=device,
                n_estimators=inner_n_estimators,
                softmax_temperature=softmax_temperature,
                average_logits=True,
                random_state=1000 + 10 * fold_idx + k,
            )
            oof[iva] = clf.fit_predict_proba(X_itr, y_train[itr], X_iva)
        inner_scores[cand["name"]] = float(roc_auc_score(y_train, oof))

    ordered_names = [c["name"] for c in CANDIDATES]
    chosen_name, reason = _pick_best_higher(inner_scores, ordered_names, tie_tol=tie_tol)
    chosen_cfg = next(c for c in CANDIDATES if c["name"] == chosen_name)
    return chosen_cfg, inner_scores, reason, float(time.perf_counter() - t0)


def run_glass(
    task,
    *,
    device: str = "cuda",
    n_estimators: int = 32,
    inner_n_estimators: int = 8,
    softmax_temperature: float = 0.9,
) -> Dict[str, Any]:
    """Evaluate SimPhys on all 5 official folds of `matbench_glass` using upstream probability scoring."""
    t0 = time.perf_counter()
    for fold in task.folds:
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)

        tr_formulas = tr_in.astype(str).tolist()
        te_formulas = te_in.astype(str).tolist()
        y_tr = tr_out.to_numpy(dtype=bool)

        chosen, inner_scores, reason, sel_s = _select_candidate_inner_cv(
            tr_formulas,
            y_tr,
            fold_idx=fold,
            device=device,
            inner_n_estimators=inner_n_estimators,
            softmax_temperature=softmax_temperature,
        )

        tf = time.perf_counter()
        feat = AmorphousFeaturizer(
            include_fractions=chosen["include_fractions"],
            include_wt=chosen["include_wt"],
            include_descriptors=True,
        )
        X_tr = feat.fit_transform(tr_formulas)
        X_te = feat.transform(te_formulas)

        clf = SimPhysClassifier(
            device=device,
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            average_logits=True,
            random_state=42 + fold,
        )
        probs = clf.fit_predict_proba(X_tr, y_tr, X_te)
        fit_s = float(time.perf_counter() - tf)

        task.record(
            fold,
            [float(v) for v in probs],
            params={
                "protocol": "per_fold_nested_5fold_cv",
                "backbone": "TabICLv2 (tabicl-classifier-v2-20260212.ckpt)",
                "n_estimators": int(n_estimators),
                "inner_n_estimators": int(inner_n_estimators),
                "softmax_temperature": float(softmax_temperature),
                "average_logits": True,
                "selected_candidate": chosen["name"],
                "include_fractions": chosen["include_fractions"],
                "include_wt": chosen["include_wt"],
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
            f"  [matbench_glass | sel={chosen['name']:14s}] fold {fold}: "
            f"ROC-AUC={fs['rocauc']:.4f} | BAcc={fs['balanced_accuracy']:.4f} | "
            f"F1={fs['f1']:.4f} (sel={sel_s:.1f}s + fit={fit_s:.1f}s)",
            flush=True,
        )

    return {
        "task": "matbench_glass",
        "protocol": "per_fold_nested_5fold_cv",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "scores": task.scores,
    }
