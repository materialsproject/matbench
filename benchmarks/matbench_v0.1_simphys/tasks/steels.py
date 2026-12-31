"""Matbench v0.1 `matbench_steels` evaluation (fixed 63-descriptor metallurgy config)."""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np

from simphys.core import SimPhysRegressor
from simphys.domains.metallurgy import MetallurgyFeaturizer


def run_steels(
    task,
    *,
    device: str = "cuda",
    n_estimators: int = 32,
    output_type: str = "median",
) -> Dict[str, Any]:
    """Evaluate SimPhys on all 5 official folds of `matbench_steels`."""
    t0 = time.perf_counter()
    for fold in task.folds:
        tf = time.perf_counter()
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in = task.get_test_data(fold, include_target=False)

        y_tr = tr_out.to_numpy(dtype=float)
        feat = MetallurgyFeaturizer(
            include_wt=True,
            include_sqrt=False,
            include_descriptors=True,
        )
        X_tr = feat.fit_transform(tr_in.astype(str).tolist())
        X_te = feat.transform(te_in.astype(str).tolist())

        model = SimPhysRegressor(
            device=device,
            n_estimators=n_estimators,
            output_type=output_type,
            use_dual_scale=True,
            random_state=42 + fold,
        )
        preds = model.fit_predict(X_tr, y_tr, X_te)
        fit_s = float(time.perf_counter() - tf)

        task.record(
            fold,
            [float(v) for v in preds],
            params={
                "protocol": "fixed_5fold_cv",
                "backbone": "TabICLv2 (tabicl-regressor-v2-20260212.ckpt)",
                "output_type": output_type,
                "use_dual_scale": True,
                "n_estimators": int(n_estimators),
                "n_features": int(X_tr.shape[1]),
                "final_fit_predict_seconds": fit_s,
                "random_state": 42 + fold,
            },
        )
        fold_key = task.folds_map[fold]
        fs = task.results[fold_key]["scores"]
        print(
            f"  [matbench_steels | fixed] fold {fold}: "
            f"MAE={fs['mae']:.4f} MPa | RMSE={fs['rmse']:.4f} | "
            f"MaxErr={fs['max_error']:.4f} ({fit_s:.1f}s)",
            flush=True,
        )

    return {
        "task": "matbench_steels",
        "protocol": "fixed_5fold_cv",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "scores": task.scores,
    }
