# Baku-Hurdle-Gap — Matbench `matbench_expt_gap`

Pure composition-only, zero-pretraining nested-stacking Bayes-optimal L1 hurdle model for `matbench_expt_gap`.

## Official 5-Fold Results
- **Mean MAE:** `0.248254 ± 0.007447 eV`
- **Per-fold MAEs:** `fold_0 = 0.24579`, `fold_1 = 0.26028`, `fold_2 = 0.25299`, `fold_3 = 0.24012`, `fold_4 = 0.24209`
- **Zero external pretraining / zero external labels / zero DFT features**

## Method
1. **Label-free composition featurization (`fx_feats.py`):** Magpie + extended elemental statistics + matminer composition presets + solid-state anion/cation oxidation/d-electron/electronegativity physics descriptors.
2. **Leakage-free nested stacking (`fx_lib.py`, `fx_model_gap_v2.py`):** Strictly inside each official training fold, 5-fold stratified OOF predictions are computed from 4 zero-gap/metal classifiers (LightGBM x2, XGBoost, ExtraTrees) and 5 positive-gap `log1p`-target regressors (LightGBM x2, ExtraTrees, XGBoost, CatBoost).
3. **Bayes-optimal L1 hurdle estimator:** Level-2 fits a logistic stack for $p_0 = P(Y = 0 \mid x)$, an L1-optimal convex combination for the positive-gap prediction, and an empirical conditional log-residual quantile table. Predictions return `0` when $p_0 \ge 0.5$ and the conditional $\tau = (0.5 - p_0)/(1 - p_0)$ quantile of $Y \mid (Y > 0, x)$ otherwise.

## Provenance & Integrity
- Source files were frozen (`chmod 444` + `SHA256SUMS`) prior to final official evaluation and verified bit-exact on an independent frozen rerun.
- Note on file encoding: PyPI `matbench==0.6` writes plain JSON even to `.json.gz`; `results.json.gz` is that exact verified JSON byte stream wrapped in standard gzip.

## Reproduction
```bash
python run_reproduce.py
```
