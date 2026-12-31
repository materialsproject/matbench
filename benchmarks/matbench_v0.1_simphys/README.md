# SimPhys v1.0.0 — Matbench v0.1 Composition-Only Submission

Self-contained benchmark submission for **SimPhys v1.0.0** covering all four composition-only experimental tasks in Matbench v0.1 (`matbench_steels`, `matbench_glass`, `matbench_expt_is_metal`, and `matbench_expt_gap`).

- **Upstream Repository**: https://github.com/simoje/SimPhys
- **Release Tag**: `v1.0.0` (commit `25f2528a4ce6e071f7fc1ff3b7a2f2cbc70209ba`)
- **License**: MIT (see `LICENSE` in this directory)
- **Verified Upstream Matbench Commit**: `102cff4f2765abf6222348b98e65f65957b6e77e`

## Method Summary

SimPhys decouples analytical domain-physics compositional descriptors from the open-source pre-trained hierarchical Tabular Transformer **TabICLv2** (BSD-3-Clause, `tabicl==2.2.1`):

- **Domain-Physics Plugins** (`simphys/domains/`):
  - `metallurgy.py` (`63` descriptors) for `matbench_steels`;
  - `amorphous.py` (`117` descriptors, backed by the 75-element, 2,628-pair Takeuchi–Inoue 2005 binary enthalpy table in `_miedema_ti2005.py`) for `matbench_glass`;
  - `electronic.py` (`157` descriptors) shared across `matbench_expt_is_metal` and `matbench_expt_gap`.
- **In-Context Learning Engine** (`simphys/core/icl_engine.py`):
  - `SimPhysRegressor`: dual-scale (`raw` + `log1p`) conditional median estimation (`output_type="median"`);
  - `SimPhysClassifier`: continuous positive-class probabilities in `[0, 1]`;
  - `SimPhysHurdleRegressor`: Bayes-median-motivated zero-inflated $L_1$ quantile hurdle estimator for non-negative point-mass-at-zero targets.
- **Pre-trained Checkpoints**: Uses the publicly released `tabicl==2.2.1` default checkpoints (`tabicl-classifier-v2-20260212.ckpt` and `tabicl-regressor-v2-20260212.ckpt`). According to the upstream TabICLv2 documentation and paper (Qu et al., 2026), these checkpoints were pretrained on synthetically generated tabular datasets. SimPhys performs no additional pretraining or gradient-based fine-tuning on Materials Project, Matbench, or other materials datasets.
- **No Cross-Task Label Transfer**: In `matbench_expt_gap`, the hurdle classifier is trained exclusively on the binary indicator `y > 0` derived from the current training fold's band-gap labels. No labels, fitted models, or predictions are transferred from `matbench_expt_is_metal`.

## Evaluation Protocol

All four tasks were evaluated using the official Matbench v0.1 five-fold splits:

- `matbench_steels`: fixed 63-descriptor metallurgy configuration with dual-scale conditional median estimation (`n_estimators=32`).
- `matbench_glass`: per-fold independent nested 5-fold stratified CV (`inner_n_estimators=8`, `tie_tol=1e-4`) over three candidates (`G117_phys_only`, `G117_at`, `G117_atwt`), refitted on the full outer training partition (`n_estimators=32`).
- `matbench_expt_is_metal`: per-fold independent nested 5-fold stratified CV (`inner_n_estimators=8`, `tie_tol=1e-4`) over two candidates (`E157_at`, `E157_atwt`), refitted on the full outer training partition (`n_estimators=32`).
- `matbench_expt_gap`: per-fold independent nested 5-fold CV (`inner_n_estimators=8`, `tie_tol=1e-4`) over two candidates (`E157_direct`, `E157_hurdle`), refitted on the full outer training partition (`n_estimators=32`).

Feature design and candidate configurations were informed by exploratory analyses on the benchmark. In the reported evaluation runs, fresh featurizers and estimators are instantiated for each outer fold. Element vocabularies, variance filtering, and model selection are fitted or performed exclusively within the corresponding training partitions. Outer-test targets are excluded from feature fitting, model selection, and prediction during these runs.

## Recorded 5-Fold Results

| Task | Samples | Primary Metric | SimPhys v1.0.0 (5-Fold Mean ± Std) | Protocol |
|---|---:|---|---:|---|
| `matbench_expt_gap` | 4,604 | MAE (eV) ↓ | `0.2390 ± 0.0088` | Nested 5-fold CV (2 candidates) |
| `matbench_expt_is_metal` | 4,921 | ROC-AUC ↑ | `0.9863 ± 0.0018` | Nested 5-fold CV (2 candidates) |
| `matbench_steels` | 312 | MAE (MPa) ↓ | `74.34 ± 10.42` | Fixed 5-fold CV |
| `matbench_glass` | 5,680 | ROC-AUC ↑ | `0.9623 ± 0.0061` | Nested 5-fold CV (3 candidates) |

## Environment & Reproduction

### Environment Notes

- **Recommended upstream reproduction environment**: **Python >= 3.12** (as required by upstream `materialsproject/matbench/setup.py`), installing upstream Matbench at commit `102cff4f2765abf6222348b98e65f65957b6e77e` (do **not** use legacy PyPI `matbench==0.6`, which lacks `task.unload()` and binarizes classification probabilities before computing ROC-AUC).
- **Original local benchmark environment**: Python `3.11.18`, PyTorch `2.6.0+cu124` (CUDA 12.4) on 1× NVIDIA RTX 4060 (8 GB VRAM), `tabicl==2.2.1`, `pymatgen==2026.10.24`, `matminer==0.10.1`, `scikit-learn==1.9.1`, `numpy==2.2.6`, `pandas==2.3.3`, validated against upstream Matbench commit `102cff4f2765abf6222348b98e65f65957b6e77e`.

### Installation

```bash
# 1. Install PyTorch (CUDA 12.4 GPU build; omit --index-url for CPU-only)
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Install pinned scientific & TabICLv2 dependencies
python -m pip install tabicl==2.2.1 pymatgen==2026.10.24 matminer==0.10.1 scikit-learn==1.9.1 numpy==2.2.6 pandas==2.3.3

# 3. Install verified upstream Matbench (or run directly inside a materialsproject/matbench checkout)
python -m pip install --no-deps "git+https://github.com/materialsproject/matbench.git@102cff4f2765abf6222348b98e65f65957b6e77e"
```

### Running Reproduction

When executed inside a `materialsproject/matbench` checkout, `run_simphys.py` automatically prioritizes the repository's upstream `matbench` package and verifies at startup that continuous probability ROC-AUC scoring and `task.unload()` are available. By default, output is written to `reproduced_results.json.gz` so the submitted `results.json.gz` archive is never overwritten.

```bash
# Reproduce all four tasks into reproduced_results.json.gz
python run_simphys.py --device cuda

# Or reproduce any individual task
python run_simphys.py --tasks matbench_steels --device cuda --out reproduced_steels.json.gz
python run_simphys.py --tasks matbench_glass --device cuda --out reproduced_glass.json.gz
python run_simphys.py --tasks matbench_expt_is_metal --device cuda --out reproduced_is_metal.json.gz
python run_simphys.py --tasks matbench_expt_gap --device cuda --out reproduced_expt_gap.json.gz
```

Replace `--device cuda` with `--device cpu` if running without a GPU. On 1× NVIDIA RTX 4060 (8 GB), final 5-fold fit/inference totals `16.6 min` across all four tasks (`67.7 min` end-to-end including nested 5-fold CV selection on `glass`, `expt_is_metal`, and `expt_gap`).
