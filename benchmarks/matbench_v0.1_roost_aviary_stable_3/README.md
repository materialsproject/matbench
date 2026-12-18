# RooSt-tuned(3)-stable on all 13 Matbench tasks

Relates to [materialsproject/matbench#116](https://github.com/materialsproject/matbench/issues/116).
Submitting author: **liuxiaotong (liuxiaotong15)**. This is a **local, unpublished draft**; these files
do not create a GitHub comment or pull request and do not imply leaderboard acceptance.

All 13 tasks and 65 official test folds have independently passed verification.
Every score comes from a new version-3, protocol-5 run with the same scatter
repair and training stability policy. No failed or unfinished task is silently omitted. The
combined result preserves each v3 task's recorded predictions exactly. Earlier
results, model weights and validation selections never enter these current scores.

## Results and timing

| Task | Samples | Metric | Five-fold mean ± population std | Unit | Device | Task wall time (h)* |
|---|---:|---|---:|---|---|---:|
| `matbench_steels` | 312 | MAE | 106.26918045 ± 23.97858629 | MPa | cpu | 1.929 |
| `matbench_jdft2d` | 636 | MAE | 50.45036517 ± 12.53068143 | meV/atom | cpu | 0.746 |
| `matbench_phonons` | 1,265 | MAE | 53.43251527 ± 12.08473231 | cm^-1 | cpu | 1.644 |
| `matbench_expt_gap` | 4,604 | MAE | 0.39012461 ± 0.03322377 | eV | cuda | 5.692 |
| `matbench_dielectric` | 4,764 | MAE | 0.32381988 ± 0.06875722 | unitless | cpu | 5.570 |
| `matbench_expt_is_metal` | 4,921 | ROCAUC | 0.96341476 ± 0.00375251 | unitless | cuda | 3.816 |
| `matbench_glass` | 5,680 | ROCAUC | 0.93370169 ± 0.01427582 | unitless | cuda | 5.885 |
| `matbench_log_gvrh` | 10,987 | MAE | 0.10059380 ± 0.00274514 | log10(GPa) | cuda | 11.192 |
| `matbench_log_kvrh` | 10,987 | MAE | 0.07468642 ± 0.00361920 | log10(GPa) | cuda | 11.005 |
| `matbench_perovskites` | 18,928 | MAE | 0.40200707 ± 0.00673764 | eV/unit cell | cuda | 15.239 |
| `matbench_mp_gap` | 106,113 | MAE | 0.23942435 ± 0.00553574 | eV | cuda | 120.573 |
| `matbench_mp_is_metal` | 106,113 | ROCAUC | 0.95828340 ± 0.00091369 | unitless | cuda | 82.313 |
| `matbench_mp_e_form` | 132,752 | MAE | 0.08250896 ± 0.00197701 | eV/atom | cuda | 129.477 |

MAE is lower-is-better; probability ROC AUC is higher-is-better. The standard
deviation uses `ddof=0` across five fold scores; it is not a confidence interval.
Scores are the unweighted fold mean, not a pooled prediction metric. Additional
metrics, including balanced accuracy at `p > 0.5`, are retained in each task's
summary and the unchanged result file.

*Task wall time is available here only for a single complete task invocation.
All 13 rows describe the current corrected rerun. Task jobs overlap under
CPU/GPU concurrency, so summing their times
is **not total elapsed time and is not GPU-hours**. An orchestrator runtime report is included in `runtime.json`; its stated scope determines concurrent elapsed wall time.
The 13 new tasks completed 85,077 model epochs;
their recorded epoch timers sum to 393.791
hours. That sum omits preprocessing/setup, last-checkpoint serialization, final
inference, verification and incomplete work lost on interruption. Full timing
scope, per-task devices and invocation counts are in `compute.json`.

## Model inputs and frozen training procedure

RooSt receives elemental-composition graphs for every task. For the nine official
structure-input tasks, the code uses only each structure's elemental composition;
it discards lattice, coordinates and structural neighborhoods. This is a
composition-only model evaluated on those tasks, not a crystal-structure model.
Polymorphs sharing a composition therefore cannot be distinguished by this input.

The declared per-task plans freeze the candidate set and compute budget before
new test scoring. Each official outer-training fold supplies a seeded 10% inner
validation set. Search candidates run 100 epochs, the two best continue the same
optimizer/random states to 250 total epochs, and inner validation selects the
configuration and earliest best epoch. Regression selects minimum MAE; binary
classification uses a stratified holdout and maximum probability ROC AUC.
See each actual task plan/protocol for its candidate list and exact settings.

The selected model is initialized afresh three times with fixed seeds and
trained for the selected epoch count on the entire outer-training fold, including
the former inner holdout. Regression target normalizers are refitted only on that
training data. The final predictions are unweighted means of three models.
Classification uses two-logit cross-entropy and `softmax[:, 1] = P(target=True)`;
probabilities remain finite floats in [0, 1] and are not thresholded before recording.
All five final fold ensembles finish before their task's test scores are recorded.

## Uniform numerical policy and historical test exposure

All tasks use the process-local `scatter_extrema.py` adapter, identified by the
complete `numerical_repair` dictionary and SHA256 in every plan, protocol and
independent report. It replaces Aviary grouped `amax`/`max` and `amin`/`min` with
PyTorch native extrema reduction (`include_self=False`). Its input clone retains
autograd connectivity and preserves values needed by backward when the upstream
attention code subsequently modifies its gate in place. Other reductions retain
their original implementation. The adapter is scoped and restored on exit; it
does not edit the installed Aviary package.

Protocol version 5 adds one `training_stability.py` policy across **all 13 tasks,
all search trials and all refit members**. Robust L1 uses a standard-deviation
floor of 0.001 in normalized target units, applying the same effective log-standard
deviation to both terms of its loss. This floor changes the robust objective.
Ordinary L1 and cross-entropy objectives are unchanged. Global gradient clipping
at norm 1.0 applies to every candidate, including ordinary L1 and classification
cross-entropy; the norm is computed in float64. Finite-value guards stop a failing
trial rather than skipping batches or sanitizing non-finite values. This changes
optimization and is explicitly recorded in every plan, protocol and verification
report, with the same complete policy identity and helper source hash.

The earlier v1 run exposed an upstream grouped-extrema correctness bug. A later
v2 dielectric refit still failed; CPU replay identified overflow in the robust
loss's `exp(-log_std)`. A separate dielectric recovery used a floor and gradient
clipping, producing a mixed set of 12 v2 tasks and one recovery task. That earlier
set is historical context only. The present run applies the stability policy
uniformly and retrains all 13 tasks from scratch, including new validation search
and all refit seeds; no successful older task is grandfathered in.

The original smaller, one-model gap baseline had MAE **0.4418407550 eV**.
Its test performance was observed before the tuned gap experiment was designed.
The earlier tuned gap, v1, and **all 13 scores from the completed 12-v2-plus-one-
dielectric-recovery set were known before this run**. `prior_experiments.json`
freezes the historical score/failure
snapshot, including timestamps and source hashes. A recorded historical
"running" state means running at that snapshot, not an assertion about current
process state. `historical_context/` contains earlier gap summaries separately.
These are historical context only, never candidate rows for the current benchmark.

This is an exploratory follow-up with prior test exposure. The policy was
generalized because of numerical failures and the need for a uniform configuration,
not by selecting the better historical test scores. Candidate grids, seeds,
budgets and ensemble rules remain frozen; each new task selects its configuration
and epoch using only its own training-fold validation data. All corrected results
are reported even when worse than an earlier result. There is **no best-of-old-and-new
selection**, no silent fallback to historical predictions, and no retrospective
candidate addition based on these test scores. This is not an exact reproduction
of the paper's original 10-model ensemble.

## Reproduction and evidence

Observed Python: `3.12.7`; PyTorch: `2.12.0+cu126`.
`requirements.txt` pins dependencies and Aviary/Matbench Git revisions; task
protocols preserve complete observed software/source hashes and execution settings.
The model uses the pretrained `matscholar200` elemental embedding, with trainability
selected according to the frozen candidate. No external supervised property model
is introduced by this workflow.

The source bundle contains the orchestrator, general task runner, scatter
adapter, stability helper and identity, task plans, independent verifier, merger and packager.
The orchestrator and recorded invocations preserve this host's workspace layout;
they are not a relocatable launcher. From the compact `submission/` directory,
a direct new-task invocation is:

```bash
python -m pip install -r requirements.txt
# The frozen policy requires the exact observed build; see environment limits below.
python -c "import torch; assert str(torch.__version__) == '2.12.0+cu126', torch.__version__"
export MATMINER_DATA="$PWD/datasets"
mkdir -p "$MATMINER_DATA"
python run_task.py --task matbench_steels --plan plans/matbench_steels.json --output runs/tasks/matbench_steels --device cpu --threads 4
python verify_task.py --run-dir runs/tasks/matbench_steels --plan plans/matbench_steels.json --device cpu --threads 4 > runs/tasks/matbench_steels/verification.json
```

Use `--device cuda --threads 2` on the declared GPU tasks. Experimental gap uses this same new
runner and its own `plans/matbench_expt_gap.json`, like every other current task.
The task loader prepares the official dataset in `MATMINER_DATA` if missing;
the runner checks its bytes against the frozen task-plan hash before training.
Exact CPU/GPU or cross-hardware bitwise agreement is not asserted. Do not change
the plan mid-run or reuse a run directory with a changed source/protocol.

Dataset SHA256 and official-split fingerprints are preserved in task protocols
and the available dataset-cache manifest. Raw datasets and model/optimizer
checkpoints are not duplicated in these zip files. Full local checkpoints remain
at the original run paths recorded by the merge manifest. To replay checkpoint
verification, use those runs or retrain from the included sources. This archive
contains full saved predictions and selection histories, not pretrained weights.

## Verification and reproduction boundaries

The formal suite completed all 13 tasks, 65 official folds, and 195 fresh refit
members. Each task verifier ran after that task completed, replaying its saved
members and selected validation checkpoint on its declared device. The recorded
maximum absolute difference for all 195 refit prediction replays is zero. This
is evidence about those saved weights in the recorded execution environment;
it is not a second independent end-to-end training run or a numerical bound for
other hardware, library versions, seeds, or retraining runs.

Fold isolation follows the official sample IDs. Inner validation is drawn only
from outer training, normalization is fit only to the relevant training targets,
and the outer test labels do not enter fitting or model/epoch selection. The
complete dataset is nevertheless loaded for integrity fingerprints and target
domain checks. There is no cross-task joint training. The split protocol does
not enforce composition-group disjointness or provide an unseen external test
set; repeated compositions and polymorphs remain in the official benchmark.

The formal environment used Python 3.12.7 and **PyTorch 2.12.0+cu126**. The
`torch==2.12.0` dependency entry alone does not select that exact CUDA build,
package index, driver, or complete environment. The assertion in the example
checks the observed build before training. Dependency installation into a clean
environment has not been validated here; the installation command is a setup
starting point, not a tested one-command environment reconstruction. The
protocols record the observed versions and use deterministic algorithms in
`warn_only` mode with TF32 disabled, which is not a cross-device determinism
proof.

The lightweight archives omit model and optimizer weights and raw datasets.
External readers can inspect predictions, plans, source and provenance, but
checkpoint replay needs the original local runs or newly trained checkpoints.
The retained absolute paths are machine-specific audit references. They do not
make the orchestrator portable. These limits apply even though the submission
format, scores and stored artifacts pass their checks.

## Checks and publication

`verification.json` describes the verified all-task merge; every task also has
its own independent report. Packaging rechecks those fingerprints, full task/fold
coverage, preserved predictions, shared scatter and training-stability identities, and source
identity. The latest available official checker reports/logs are included in `checks/`; inspect their actual statuses.
`sha256_manifest.json` fingerprints the delivered files. The compact `submission/`
directory includes the results, source, plans, dependencies, provenance and check
reports, while the complete lightweight archive additionally retains per-epoch
evidence and per-member predictions.

Before a public contribution, run the pinned Matbench submission policy and
repository structure checks on the actual draft folder. Final review and a later
PR are separate from this local packaging step; the intended PR references
**Relates to #116**.

Reference: Goodall and Lee (2020), [Predicting materials properties without crystal
structure](https://doi.org/10.1038/s41467-020-19964-7).

This compact draft omits full per-epoch/member evidence and original per-task gzip copies. Those are in the accompanying full lightweight archive. Checkpoint replay needs the original full local runs or a retraining; this directory alone does not contain weights.

Checker log copies remove trailing spaces for repository formatting only.
`checks/log_provenance.json` retains each original and formatted log hash; the
original logs remain unchanged in the full automated experiment archive.
