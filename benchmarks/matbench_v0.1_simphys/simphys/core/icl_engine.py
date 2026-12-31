"""TabICLv2-based tabular regressor and classifier for SimPhys."""

from __future__ import annotations

import gc
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier, TabICLRegressor


def _release_cuda_cache(device: str) -> None:
    """Release cached GPU memory between sequential TabICLv2 sub-models."""
    gc.collect()
    if str(device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class SimPhysRegressor:
    """Lightweight TabICLv2 regressor for small-sample alloy property prediction.

    Fits two independent TabICLv2 estimators per call—on the raw target scale and,
    when all training targets are non-negative and ``use_dual_scale=True``, on the
    ``log1p`` scale (inverted via ``expm1``)—and returns their arithmetic average.
    Each ``fit`` call instantiates fresh TabICLv2 models to prevent cross-fold state
    carry-over.
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        n_estimators: int = 32,
        output_type: str = "median",
        use_dual_scale: bool = True,
        batch_size: Optional[int] = 8,
        random_state: int = 42,
    ) -> None:
        if output_type not in ("median", "mean"):
            raise ValueError(f"output_type must be 'median' or 'mean', got {output_type!r}")
        self.device = device
        self.n_estimators = int(n_estimators)
        self.output_type = output_type
        self.use_dual_scale = bool(use_dual_scale)
        self.batch_size = batch_size
        self.random_state = int(random_state)

        self._raw_model: Optional[TabICLRegressor] = None
        self._log_model: Optional[TabICLRegressor] = None

    @staticmethod
    def _to_float32(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[float]) -> "SimPhysRegressor":
        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=float).ravel()

        self._raw_model = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        self._raw_model.fit(X_arr, y_arr)

        if self.use_dual_scale and bool(np.all(y_arr >= 0.0)):
            self._log_model = TabICLRegressor(
                device=self.device,
                n_estimators=self.n_estimators,
                batch_size=self.batch_size,
                random_state=self.random_state + 100,
            )
            self._log_model.fit(X_arr, np.log1p(y_arr))
        else:
            self._log_model = None
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._raw_model is None:
            raise RuntimeError("SimPhysRegressor must be fitted before calling predict().")

        X_arr = self._to_float32(X)
        pred_raw = np.asarray(
            self._raw_model.predict(X_arr, output_type=self.output_type), dtype=float
        ).ravel()
        if self._log_model is None:
            return pred_raw

        pred_log = np.expm1(
            np.asarray(
                self._log_model.predict(X_arr, output_type=self.output_type), dtype=float
            ).ravel()
        )
        return 0.5 * (pred_raw + pred_log)

    def fit_predict(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: Sequence[float],
        X_test: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Fit and predict sequentially to keep peak VRAM minimal on 8 GB GPUs."""
        X_tr = self._to_float32(X_train)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        X_te = self._to_float32(X_test)

        raw_model = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        raw_model.fit(X_tr, y_tr)
        pred_raw = np.asarray(
            raw_model.predict(X_te, output_type=self.output_type), dtype=float
        ).ravel()
        del raw_model
        _release_cuda_cache(self.device)

        if not (self.use_dual_scale and bool(np.all(y_tr >= 0.0))):
            return pred_raw

        log_model = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state + 100,
        )
        log_model.fit(X_tr, np.log1p(y_tr))
        pred_log = np.expm1(
            np.asarray(
                log_model.predict(X_te, output_type=self.output_type), dtype=float
            ).ravel()
        )
        del log_model
        _release_cuda_cache(self.device)
        return 0.5 * (pred_raw + pred_log)


class SimPhysClassifier:
    """Lightweight TabICLv2 binary classifier emitting calibrated positive-class probabilities.

    Instantiates a fresh ``TabICLClassifier`` on every ``fit`` call to guarantee
    strict cross-fold isolation. Designed for probability-first scientific
    classification benchmarks (ROC-AUC and thresholded balanced accuracy).
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        n_estimators: int = 32,
        softmax_temperature: float = 0.9,
        average_logits: bool = True,
        batch_size: Optional[int] = 8,
        random_state: int = 42,
    ) -> None:
        self.device = device
        self.n_estimators = int(n_estimators)
        self.softmax_temperature = float(softmax_temperature)
        self.average_logits = bool(average_logits)
        self.batch_size = batch_size
        self.random_state = int(random_state)

        self._model: Optional[TabICLClassifier] = None
        self._pos_idx: int = 1

    @staticmethod
    def _to_float32(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[bool | int]) -> "SimPhysClassifier":
        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=bool).astype(np.int64).ravel()

        self._model = TabICLClassifier(
            device=self.device,
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            average_logits=self.average_logits,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        self._model.fit(X_arr, y_arr)
        classes = list(self._model.classes_)
        if 1 not in classes:
            raise ValueError(f"Positive class (1/True) missing from fitted classes: {classes}")
        self._pos_idx = classes.index(1)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("SimPhysClassifier must be fitted before calling predict_proba().")
        X_arr = self._to_float32(X)
        probs = np.asarray(self._model.predict_proba(X_arr), dtype=np.float64)
        if not np.all(np.isfinite(probs)):
            raise ValueError("TabICLClassifier produced non-finite probabilities.")
        return np.clip(probs, 0.0, 1.0)

    def predict_positive_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return 1D finite float64 probabilities for target=True in [0, 1]."""
        return self.predict_proba(X)[:, self._pos_idx].copy()

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return self.predict_positive_proba(X) > float(threshold)

    def fit_predict_proba(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: Sequence[bool | int],
        X_test: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        return self.fit(X_train, y_train).predict_positive_proba(X_test)


class SimPhysHurdleRegressor:
    """Zero-inflated L1-optimal Bayes median regressor built on TabICLv2.

    For non-negative targets with a point mass at zero (e.g., experimental band
    gaps where ~53% of compounds are metals with Eg = 0 eV), the exact L1 (MAE)
    Bayes-optimal point estimate is the conditional median of the mixture:

        y_hat(x) = 0                               if p(x) <= 0.5
                 = Q_{Y+ | x}((p(x) - 0.5) / p(x)) if p(x) > 0.5

    where p(x) = P(Y > 0 | x) is estimated by a fresh ``SimPhysClassifier`` and
    Q_{Y+ | x}(alpha) is interpolated from dual-scale (raw + log1p, equivariant
    under monotone log1p) conditional quantiles of fresh ``TabICLRegressor``
    models fitted strictly on positive training observations (Y > 0).
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        n_estimators: int = 32,
        use_dual_scale: bool = True,
        n_quantile_grid: int = 50,
        batch_size: Optional[int] = 4,
        random_state: int = 42,
    ) -> None:
        self.device = device
        self.n_estimators = int(n_estimators)
        self.use_dual_scale = bool(use_dual_scale)
        self.n_quantile_grid = int(n_quantile_grid)
        self.batch_size = batch_size
        self.random_state = int(random_state)

        self._clf: Optional[SimPhysClassifier] = None
        self._raw_pos: Optional[TabICLRegressor] = None
        self._log_pos: Optional[TabICLRegressor] = None
        self._alphas: np.ndarray = np.linspace(0.01, 0.50, self.n_quantile_grid, dtype=np.float64)

    @staticmethod
    def _to_float32(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[float]) -> "SimPhysHurdleRegressor":
        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=float).ravel()
        pos_mask = y_arr > 0.0

        self._clf = SimPhysClassifier(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state,
        ).fit(X_arr, pos_mask)

        X_pos = X_arr[pos_mask]
        y_pos = y_arr[pos_mask]
        self._raw_pos = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state + 10,
        )
        self._raw_pos.fit(X_pos, y_pos)

        if self.use_dual_scale:
            self._log_pos = TabICLRegressor(
                device=self.device,
                n_estimators=self.n_estimators,
                batch_size=self.batch_size,
                random_state=self.random_state + 110,
            )
            self._log_pos.fit(X_pos, np.log1p(y_pos))
        else:
            self._log_pos = None
        return self

    @staticmethod
    def _interp_conditional_quantile(
        p_pos: np.ndarray,
        q_grid: np.ndarray,
        alphas: np.ndarray,
    ) -> np.ndarray:
        """Exact L1 Bayes median: 0 if p<=0.5 else Q_{Y+}((p-0.5)/p)."""
        out = np.zeros(len(p_pos), dtype=np.float64)
        active = p_pos > 0.5
        if not np.any(active):
            return out
        alpha_star = np.clip((p_pos[active] - 0.5) / p_pos[active], alphas[0], alphas[-1])
        q_active = q_grid[active]
        res = np.empty(len(alpha_star), dtype=np.float64)
        for i, a_val in enumerate(alpha_star):
            # Enforce monotone non-decreasing quantile curve before interpolation
            q_row = np.maximum.accumulate(np.clip(q_active[i], 0.0, None))
            res[i] = float(np.interp(a_val, alphas, q_row))
        out[active] = np.clip(res, 0.0, None)
        return out

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._clf is None or self._raw_pos is None:
            raise RuntimeError("SimPhysHurdleRegressor must be fitted before calling predict().")
        X_arr = self._to_float32(X)
        p_pos = self._clf.predict_positive_proba(X_arr)
        alpha_list = [float(a) for a in self._alphas]

        q_raw = np.asarray(
            self._raw_pos.predict(X_arr, output_type="quantiles", alphas=alpha_list),
            dtype=np.float64,
        )
        pred_raw = self._interp_conditional_quantile(p_pos, q_raw, self._alphas)
        if self._log_pos is None:
            return pred_raw

        q_log = np.asarray(
            self._log_pos.predict(X_arr, output_type="quantiles", alphas=alpha_list),
            dtype=np.float64,
        )
        q_log_inv = np.expm1(q_log)
        pred_log = self._interp_conditional_quantile(p_pos, q_log_inv, self._alphas)
        return 0.5 * (pred_raw + pred_log)

    def fit_predict(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: Sequence[float],
        X_test: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """Fit and predict the three hurdle stages sequentially to stay within 8 GB VRAM."""
        X_tr = self._to_float32(X_train)
        y_tr = np.asarray(y_train, dtype=float).ravel()
        X_te = self._to_float32(X_test)
        pos_mask = y_tr > 0.0
        alpha_list = [float(a) for a in self._alphas]

        clf = SimPhysClassifier(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        p_pos = clf.fit_predict_proba(X_tr, pos_mask, X_te)
        del clf
        _release_cuda_cache(self.device)

        X_pos = X_tr[pos_mask]
        y_pos = y_tr[pos_mask]

        raw_pos = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state + 10,
        )
        raw_pos.fit(X_pos, y_pos)
        q_raw = np.asarray(
            raw_pos.predict(X_te, output_type="quantiles", alphas=alpha_list),
            dtype=np.float64,
        )
        del raw_pos
        _release_cuda_cache(self.device)
        pred_raw = self._interp_conditional_quantile(p_pos, q_raw, self._alphas)
        if not self.use_dual_scale:
            return pred_raw

        log_pos = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            random_state=self.random_state + 110,
        )
        log_pos.fit(X_pos, np.log1p(y_pos))
        q_log = np.asarray(
            log_pos.predict(X_te, output_type="quantiles", alphas=alpha_list),
            dtype=np.float64,
        )
        del log_pos
        _release_cuda_cache(self.device)
        pred_log = self._interp_conditional_quantile(p_pos, np.expm1(q_log), self._alphas)
        return 0.5 * (pred_raw + pred_log)
