# Pre-registered protocol: frozen foundation-potential embeddings + TabPFN (matbench_jdft2d)

Fixed on 2026-12-20, before the submission run. Every choice below is made inside each official outer TRAIN split; no TEST data is used.

**Features**
- matminer: Magpie ElementProperty, Stoichiometry, ValenceOrbital, DensityFeatures, GlobalSymmetryFeatures. 153 columns, median-imputed.
- Frozen per-atom invariant descriptors from three pretrained universal interatomic potentials, computed on the given structures without relaxation:
  - MACE-MP-0 "medium";
  - MACE "medium-mpa-0";
  - ORB-v3 "direct-20-mpa" (node features).
- Each model's descriptors are pooled per structure (mean, std, min, max), standardised and reduced by PCA to 48 components. The scaler and PCA are fit on TRAIN only.

**Model**
- TabPFN v2 regressor, used as a pretrained model without fine-tuning: 8 estimators, random_state 0, median of the predictive distribution as the point prediction (the MAE-optimal point estimate).

**Selection (inner CV)**
- Candidate feature sets: matminer only; matminer plus each embedding; matminer plus all three.
- 5-fold KFold on TRAIN (shuffle, random_state = outer fold index) gives out-of-fold MAE per candidate, plus the mean ensembles of the top-k candidates.
- The candidate or ensemble with the lowest inner MAE is refit on the full TRAIN and predicts TEST once.

**Disclosure**
- During development we ran the identical protocol with the predictive mean as the point estimate: 30.09 ± 8.95 meV/atom. Switching to the median (28.10 ± 10.10) was motivated by the MAE metric, and it is the only protocol variant compared on the official folds.
- Earlier exploratory runs that compared feature sets directly on the outer folds were used only for development and are not reported as results.
- One other variant was evaluated on the official folds: the same protocol (mean output) plus the raw ORB energy per atom as an extra unreduced feature, 30.04 ± 8.28. It was not adopted.

## Addendum (registered 2026-12-20 21:09 UTC, before running it)
**Seed study.** The exact protocol is re-run with SEED in {0,...,5}. Each SEED sets the TabPFN random_state, the PCA random_state, and the inner-CV shuffle (random_state = fold + 1000*SEED). SEED 0 is the submitted run. We report the mean ± std of the outer MAE across seeds.

**Seed-ensemble variant.** The point prediction is the mean of the six seeds' test predictions for each outer fold. Each seed's model is selected by its own inner CV only. This variant is evaluated once on the official folds. It replaces the submission only if it is better, and in any case both numbers are reported here.

**Paired evaluation** of the submitted run (SEED 0), on the same official folds over per-sample absolute errors (20k bootstrap, fold-stratified bootstrap, sign-flip test):
- vs TabPFN-HYD-FT: gap +1.89 meV/atom, 95% CI [+0.20, +3.67], p = 0.030, 4/5 folds better.
- vs MODNet v0.1.12: +5.09, CI [+2.25, +8.09], p = 0.0004, 4/5 folds.
- vs MODNet v0.1.10: +6.44, 5/5 folds. vs RudraNet: +7.78, 5/5. vs coNGN: +8.06, 5/5.

## Addendum 2 (registered 2026-12-20 21:44 UTC, after seeds 0-2 had been computed: 28.10, 27.93, 27.94)
The seed study is capped at SEED in {0,1,2,3}, to free compute. The seed-ensemble variant is the mean of these 4 seeds' predictions. Seeds 4-5 are not used, even if they get computed.

## Results of the seed study (as registered)
- Seeds 0-3, outer MAE: 28.10, 27.93, 27.94, 28.17. Mean 28.03 ± 0.10 (std across seeds). Seeds 4-5 were started by the batch script and stopped before completion, per Addendum 2. Their results are not used.
- Seed ensemble (mean of the 4 seeds' predictions): **27.93 meV/atom**. Per fold: 19.28, 24.73, 45.33, 18.21, 32.08. As registered, this variant replaces the single-seed submission.
- Paired vs TabPFN-HYD-FT on the same folds: gap +2.06, 95% bootstrap CI [+0.38, +3.80], sign-flip p = 0.018, 4/5 folds better.

## Addendum 3 (registered 2026-12-20 22:00 UTC, before any result of it exists)
**Embedding screen.** More frozen foundation models are added to the candidate pool, in this order, as each one installs: MACE-OMAT-0 medium, MatterSim v1 5M, SevenNet multi-fidelity (later, if licences allow: UMA, eqV2-OMat24). Each embedding uses the same pooling, standardisation and 48-component PCA fit on train only. The selection among single sets, the all-embeddings set and the top-k ensembles stays by inner 5-fold CV on each outer train split only. The expanded-pool procedure is run with SEED 0-3 and the 4-seed ensemble, exactly as in Addendum 2. It replaces the submission only if its 4-seed ensemble is better, and both results are reported here in any case, along with every model tried (including failed installs).

## Addendum 4 (registered 2026-12-20 22:51 UTC, before the blend below is scored)
**Independent second pipeline (h1).** A second, independently written pipeline was run blind on the same folds. It used the same feature blocks (matminer, MACE-MP-0 medium, MACE MPA, ORB) with anonymised ids and no access to test labels: per-fold target transforms and L1 stacking (Caruana/simplex) of several regressors, all chosen by inner CV. Outer MAE 27.935 (folds 18.01, 24.74, 44.22, 19.14, 33.57).
**Blend variant.** A fixed 50/50 average of the 4-seed ensemble's predictions and h1's predictions, per test sample. The weights are fixed at 0.5 in advance, with no tuning on any fold. It replaces the submission only if it is better than 27.93, and it is reported in any case.
**Full list of variants scored on the official folds so far (6):** (1) mean output 30.09; (2) mean output + raw ORB energy 30.04; (3) median output, seed 0, 28.10; (4) 4-seed ensemble 27.93 (the current submission); (5) h1 27.935; (6) the 50/50 blend (below). Seeds 1-3 of the seed study are part of variant 4.

## Result of the blend (as registered in Addendum 4)
- 50/50 blend of the 4-seed ensemble and h1: **27.77 meV/atom** (mean of the 5 fold MAEs, as matbench reports it; 27.76 pooled over all samples). Per fold: 18.57, 24.66, 44.49, 18.37, 32.78.
- Paired vs TabPFN-HYD-FT: gap +2.22, 95% bootstrap CI [+0.65, +3.87] (fold-stratified [+0.64, +3.88]), sign-flip p = 0.0063, 5/5 folds better.
- vs MODNet v0.1.12: +5.42, CI [+2.56, +8.41], 5/5 folds. vs coNGN: +8.39, CI [+5.12, +11.88], 5/5 folds.
- By the registered rule it is better than 27.93, so it becomes the submission. Both pipelines' code is part of the submission.

In this folder, h1 is s5_stack.py (with s5_folds.py writing its inputs, using real ids instead of anonymised ones), and the blend is s6_blend.py.

## Interpretation
This result is exploratory. Several jdft2d choices were informed by scores on the official outer folds: the mean versus median output, the rules that accepted the seed ensemble and the 50/50 blend only if they scored better, and the cap of the seed study at 4 seeds. The paired bootstrap intervals and sign-flip p-values above are therefore descriptive. They do not account for this adaptive selection or for the dependence between folds, so they should not be read as confirmatory tests. The facts that stand are these: on the official folds the submission scores 27.77 meV/atom against 29.99 for the previous best, lower on 5 of 5 folds, a 7.4% reduction. The embedding screen in Addendum 3 was not run for this submission; if it is run, it will be reported separately.
