# HermitCrab (3-seed ensemble) — matbench_expt_gap

HermitCrab is a composition-only transformer in the CrabNet family. During training it learns
crystal-structure knowledge from a fidelity-aware ALIGNN teacher. At prediction time it needs
only the chemical formula.

## Result

Using the official Matbench v0.1 folds, HermitCrab reaches an MAE of **0.2858 eV** (3-seed
ensemble; the mean single-seed MAE is 0.2889 eV). That would place it second on the
`matbench_expt_gap` leaderboard, statistically tied with Darwin (0.2865 eV). The 0.0007 eV
difference is far smaller than the fold-to-fold standard deviation of 0.0096 eV.

## Overlap disclosure

HermitCrab is pretrained on public **DFT** band gaps from Materials Project, JARVIS-DFT 3D/2D,
C2DB, SNUMAT, OQMD and a halide-perovskite set. It never uses experimental band gaps. Even so,
**3,329 of the 4,604 test compositions (72.3%) appear in that DFT data**, with computed labels.
Under this repository's review rules, a DFT gap is a close proxy for the experimental gap.

So that the comparison can be judged fairly, we scored every leaderboard entry, from its own
`results.json.gz` in this repository, on the **1,275 test compositions that never appear in any
of our data**:

| Entry | MAE, all 4,604 rows (eV) | MAE, 1,275 unseen rows (eV) |
|---|---|---|
| XStack | 0.2773 | 0.3069 |
| TabPFN_HYD_Universal_FT | 0.3171 | 0.3189 |
| Darwin | 0.2865 | 0.3243 |
| **HermitCrab (this entry)** | **0.2858** | **0.3247** |
| HermitCrab, non-distilled control | 0.3127 | 0.3463 |
| Ax/SAASBO CrabNet v1.2.7 | 0.3310 | 0.3551 |
| CrabNet | 0.3463 | 0.3615 |

On the unseen compositions, HermitCrab is tied with Darwin, behind XStack and TabPFN.

## What the result does and does not show

The method's central claim does not depend on leaderboard rank:

- Distillation beats an otherwise identical non-distilled control on all rows (0.2858 vs
  0.3127 eV) and on the unseen rows (0.3247 vs 0.3463 eV).
- HermitCrab is the best CrabNet-family entry in both views.

If the maintainers prefer, we are willing to retrain with every `matbench_expt_gap` composition
removed from pretraining and resubmit.

## Protocol

- We use the official Matbench v0.1 folds. A check script confirmed that every fold and every
  seed contains exactly the official test IDs, and that our targets equal the official values.
- Training, early stopping and checkpoint selection use only each fold's training data, through
  a validation split taken from it. The test fold is never used for training or selection.
- Seeds 42, 43 and 44 are trained independently. The recorded prediction is their mean, and the
  per-sample standard deviation across seeds is recorded as uncertainty.

## Files

- `results.json.gz`: predictions for all five folds.
- `make_matbench_submission.py`: builds `results.json.gz` from the per-seed prediction files and
  rescores it with the official scorer.
- `info.json`: metadata.

## Code and data

- **Code:** https://github.com/vineettiwari-cmd/HermitCrab
  - The per-fold Matbench training and prediction is in `rubtsov/rubtsov_benchmark.py` (run with `rubtsov/run_rubtsov.sh`).
  - The fold check and the unseen-compound comparison are in `matbench/matbench_check.py` and `matbench/compare_leakfree.py`.
- **Data, trained models and per-fold, per-seed predictions:** https://doi.org/10.5281/zenodo.24919779
