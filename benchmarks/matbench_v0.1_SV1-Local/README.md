# SV1-Local for matbench_phonons

**Retrospective evaluation.** Our upstream checkpoint was selected on separate materials with a peak metric whose settings had been informed by earlier work on public reference spectra. The [selection audit](BACKBONE.md#checkpoint-selection-and-retrospective-risk) covers all 55 candidates. This historical limitation applies even to methods with no DOS calculation downstream. No reported model or prediction was changed in this review.

This is the frozen-backbone local-curvature readout (called Bon in our internal experiment). It asks how much of a material's last phonon DOS peak can be predicted from the stiffest local atomic environments without computing its phonon spectrum.

## Reproduce

From a checkout of Matbench, install Matbench 0.6 from this repository and the dependencies in `requirements.txt`. Our CPU replay used Python 3.13. Run the commands from this submission directory. Use fresh output directories.

```sh
python audit.py
python reproduce.py --out replay
python audit.py replay/results.json.gz
python reproduce.py --fit --device cuda --out retrained
python audit.py retrained/results.json.gz
```

CPU training is supported by omitting the device argument. The Matbench dataset must be available through matminer. The default replay uses only the five included numeric head checkpoints and the external backbone. It recalculates every feature and prediction directly from the official structures. It never reads our stored results, and works if the submitted results file is moved aside. The audit script checks hashes and loads the submitted result separately.

## From coordinates to a peak estimate

1. Generate opposite 0.002 Å displacements in a periodic cell. Predict forces from the frozen quadratic response. Recover a symmetric force-constant matrix with the acoustic sum rule. Keep the mass-normalized 3×3 diagonal block at each primitive site.
2. Use the ordered on-site eigenfrequencies, local graph representation and predicted bond responses as atom features. The highest on-site frequency supplies a reference scale for each atom. An MLP predicts its log correction using the atom and the mean of all atom embeddings in the crystal.
3. Pool atom contributions by a site-count-normalized smooth maximum. A single scalar target per training material is sufficient. The backbone stays frozen. Only the readout and normalization statistics are fitted.
4. Use a new head and optimizer for every training split. In each outer training set of 1,012, select the epoch from 20, 50, 80 or 100 by three-fold inner out-of-fold MAE. Refit on all outer training rows at the selected epoch. Only those training atoms set the final feature scales. Test crystals are transformed one at a time. No joint preprocessing of the test inputs is fitted.

The input geometry is the only per-material inference input. No true DFPT quantities, spectrum, peak proxy selected by the public ORB submission, other Matbench targets or test labels enter the fit for a given fold. No reciprocal-space grid, DOS broadening or peak-finding rule enters this local readout.

## History, uncertainty and resources

**Correction to optional refitting, December 28, 2026.** The first public transcription of the training loop advanced the cosine schedule by one epoch. In the original runs, epoch `e` starts at 1 for warm-up and the cosine uses `e - 1`. We checked the corrected formula against all 1,920 recorded learning rates from 15 inner fits and five final fits. The five submitted heads, recorded inner choices, inference code, predictions and scores are unchanged. The correction applies only to `--fit`. Training batches and per-crystal feature calculations on different devices may still produce slightly different results.

This was a separately specified control in a wider study that also tested direct heads, explicit phonon calculations and auxiliary supervision. The benchmark and those studies are known to us. This submission replays the original five fitted heads, keeping the original algorithm and selection policy. It was prioritized for its minimal data dependencies. It is not claimed to be the best control, a new blind experiment or proof of transfer. A distinct history of inspecting reference spectra for explicit DOS methods is disclosed in [BACKBONE.md](BACKBONE.md).

The seed is 17. Per-fold split hashes, inner losses, chosen epochs and elapsed times are in `training_evidence.json`. The original heads ran on an A100, with about 103 seconds of summed head fitting and evaluation excluding descriptor construction and upstream training. The four upstream stages total about 4.38 device hours across different devices. Original training used Python 3.11, PyTorch 2.8.0, NumPy 1.26.4 and SciPy 1.16.2. The submitted results use the included weights with the pinned CPU replay stack. GPU scatter reductions, arithmetic precision and symmetry-library versions can cause small differences. Retraining can also change a selected epoch. The package includes the upstream weights as numeric arrays so that a reviewer need not refit the external model.
