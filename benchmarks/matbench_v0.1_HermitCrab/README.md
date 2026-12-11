# HermitCrab (3-seed ensemble, leakage-free retrain): matbench_expt_gap

HermitCrab is a composition-only transformer in the CrabNet family. During training it learns
crystal-structure knowledge from a fidelity-aware ALIGNN teacher. At prediction time it needs
only the chemical formula.

**This entry is a full retrain with every `matbench_expt_gap` composition removed from all
training data**, replacing the first version of this PR, whose DFT pretraining data contained
most of the test compositions.

## Result

On the official Matbench v0.1 folds, scored with the official scorer:

| Model | MAE (eV) | Fold sd | Mean single-seed MAE |
|---|---|---|---|
| **HermitCrab (this entry)** | **0.3189** | 0.0120 | 0.3217 |
| Same pipeline without the teacher (control) | 0.3440 | | 0.3469 |

Distillation still improves the student by 0.025 eV when no Matbench composition appears in any
training data. In the first, leaky version, the improvement was 0.027 eV (0.2858 vs 0.3127).

## What was removed

All 4,604 `matbench_expt_gap` compositions were removed from **every** stage before training:

- the ALIGNN teacher: train, validation and test splits, and its graph cache;
- the stage-A student pretraining data;
- the distillation data;
- every validation set used for model selection.

Matching used pymatgen reduced formulas and rounded fractional compositions, on both the
composition ID and the formula column. This is deliberately over-inclusive.

- 3,805 of the 4,604 compositions occurred in the original data. All their rows were removed:
  16,500 teacher rows and 23,262 student rows.
- The Matbench preparation step recomputes the overlap from the clean splits: **0 test rows**
  overlap.
- No experimental band gaps are used anywhere in pretraining, only public DFT band gaps
  (Materials Project, JARVIS-DFT 3D/2D, C2DB, SNUMAT, OQMD and a halide-perovskite set).

## Protocol

- **Folds:** the official Matbench v0.1 folds. `make_matbench_submission.py` checks every fold and
  seed against the official test IDs and target values before recording.
- **Training and selection:** per fold, training, early stopping and checkpoint selection use only
  the training split, with 10% of it held out for validation. The test fold is never used for
  training or selection.
- **Fine-tuning:** one fixed configuration per model: 200 epochs, patience 20, encoder learning
  rate 5e-5, head learning rate 5e-4, batch size 128, Tier-3 head.
- **Seeds:** 42, 43 and 44. The recorded prediction is the mean over seeds; the per-sample seed
  standard deviation is recorded as uncertainty.
- **Hyperparameters:** all teacher, student and distillation settings are those of the original
  runs, chosen on our own validation split before any Matbench run. Nothing was tuned for this
  retrain.

## Deviations from the original runs (all disclosed)

1. **Teacher from scratch.** The original teacher was warm-started from an earlier teacher trained
   on the uncleaned data, so the clean teacher trained from scratch.
   - Its epoch limit (80) was fixed before training.
   - Training was stopped after epoch 46, more than 15 epochs after its best
     validation epoch (30).
   - On the same validation rows it matches the original teacher: macro-tier MAE 0.272 vs
     0.282 eV.
2. **One discarded attempt.** Our first clean attempt used the stage-A defaults in the repository
   script (batch 256, 120 epochs, patience 15) instead of the settings recorded for the original
   stage-A run (batch 1024, 400 epochs, patience 100).
   - That stage A was undertrained (train MAE 0.41 vs 0.17 eV) and gave a Matbench MAE of
     0.4627 eV, which we saw.
   - We discarded it and reran from stage A with the original recorded settings, changing nothing
     else.
3. **Corrected overlap figure.** The first version of this PR stated 72.3% overlap. That figure
   counted only the student training and validation splits; the full overlap was 82.6%.

## Compute

This retrain ran on one laptop with an NVIDIA RTX 4060 Laptop GPU (8 GB) and CUDA 12.1.

| Step | Time |
|---|---|
| Teacher training | about 17 h (46 epochs, about 22 min each) |
| Stage-A student | about 45 min |
| 6 distillation and control runs, plus 30 Matbench fine-tunes | about 35 min |

The teacher's graph cache was reused from the original build (CPU). Building it from scratch is
part of `run_clean.sh`.

## Reproduce

1. **Code:** clone https://github.com/vineettiwari-cmd/HermitCrab at commit
   `47a45b5074da8ade55cfd75bee91b73bf1509370`.
2. **Data:** run its `setup_data.py --download` to place the Zenodo data
   (https://doi.org/10.5281/zenodo.24919779).
3. **Environment:** use the repository's `environment.yml`, plus `matminer` (see `requirements` in
   `info.json`).
4. **Build the clean project and run everything:**
   ```
   python3 hc_clean.py prepare --src <HermitCrab clone> --dst <new folder> --rubtsov <this folder>/rubtsov_benchmark.py
   bash <new folder>/scripts/run_clean.sh
   ```
   `hc_clean.py` filters the data and copies the training scripts. Its only change to them is the
   stage-A settings above, plus switching off a laptop thermal pause that does not affect results.
   `run_clean.sh` runs the teacher, stage A, distillation, the control, and the Matbench folds.
5. **Build the results file**, from `<new folder>`:
   ```
   python3 <this folder>/make_matbench_submission.py --name HermitCrab --out <output folder>
   ```

## Files

| File | Purpose |
|---|---|
| `results.json.gz` | Predictions for all five folds |
| `info.json` | Metadata |
| `hc_clean.py` | Removes the Matbench compositions, copies the scripts, writes `run_clean.sh` |
| `rubtsov_benchmark.py` | Per-fold Matbench preparation and fine-tuning |
| `make_matbench_submission.py` | Builds `results.json.gz` and rescores it with the official scorer |

`rubtsov_benchmark.py` is the repository version with one change: `--repo` (a clone of another
group's code, used only for their SNUMAT benchmark and language models) is now optional, so the
Matbench-only path needs no other repository.
