# RudraNet regression results

| Matbench task | Samples | Mean MAE | Checkpoints |
| --- | ---: | ---: | --- |
| `matbench_jdft2d` | 636 | 35.8852 meV/atom | 25 original JDFT2D V4 seed/fold checkpoints |
| `matbench_expt_gap` | 4,604 | 0.33723 eV | Five public seed-42 checkpoints |
| `matbench_phonons` | 1,265 | 41.2513 cm⁻¹ | Five public fixed-eight-cycle V6 Order-3 checkpoints |

## Inference

From the Matbench checkout root, with Python 3.12 and the replay dependencies:

```sh
python -m pip install -e . -r benchmarks/matbench_v0.1_RudraNet/requirements.txt
python benchmarks/matbench_v0.1_RudraNet/replay.py \
    --cache /path/to/triads-cache --output /path/to/replayed-results.json.gz
python -m scripts.test_submission --submission matbench_v0.1_RudraNet
```

The script runs inference on CPU. It retrieves the source at the pinned TRIADS
revision and verifies the public Hugging Face checkpoint files and Mat2Vec
assets by SHA-256. The JDFT2D ZIP is included and verified before reading its
checkpoints. The Mat2Vec hashes come from the merged RudraNet submission. These
hashes describe the available upstream assets; the original training caches
were not archived.

The historical outer KFold splits reproduce the official train and test sample
IDs for each task. The script asserts membership in both directions before
recording any fold. Fold feature means and scales are fitted only on the
reconstructed inner training partition. Predictions are then keyed to official
test IDs and recorded through Matbench.

## Checkpoint provenance

- **JDFT2D.** The [V4 Kaggle run](https://www.kaggle.com/code/rtx09x/jdft2d-v4)
  trained seeds 42, 123, 456, 789, and 1024 across five folds. This replay takes
  the mean of the five predictions for each held-out sample. The replay matches
  the saved ensemble MAE to four decimal places on all five folds.
- **Experimental band gap.** This export uses the public seed-42 checkpoint,
  the 354-channel feature builder from the [V2 notebook](https://www.kaggle.com/code/rtx09x/exptgap-v2),
  and the 100K configuration with 16 cycles recorded in the
  [experiment log](https://github.com/Rtx09x/TRIADS/blob/47ebe22/archive/research_notes/expt_gap/experiment_log_v3.md).
  The public bundle's top-level configuration lists `d_attn=64` and
  `d_hidden=96`, the same values used as defaults by the Hugging Face demo.
  The original packaging step is unavailable, so the source of the metadata
  mismatch is unverified. In each of the five saved fold states,
  `tok_proj.0.weight` has shape `(40, 6)` and `pool.0.weight` has shape
  `(72, 62)`. These shapes establish `d_attn=40` and `d_hidden=72`,
  consistent with the archived run configuration. The replay uses those
  dimensions and loads every fold with `strict=True`. The historical seed-42
  MAE was 0.3373 eV. The five-seed ensemble scored 0.3068 eV.
- **Phonons.** The checkpoint's nested configuration and tensors identify the
  eight-cycle dihedral model from the [V6 Order-3 notebook](https://www.kaggle.com/code/rtx09x/phonons-v6-new),
  which documented 41.26 cm⁻¹. Its saved target normalization matches the
  reconstructed training partitions. Replay seeds the collator's dihedral
  subsampling with the recorded seed plus the zero-based fold index. The
  earlier 41.91 cm⁻¹ result belongs to a different model.

The configurations were developed in the historical TRIADS experiments,
which report comparisons on the benchmark folds. This submission reproduces
these specific checkpoint results. It does not establish an independent held-out
estimate of the architecture-selection process.
