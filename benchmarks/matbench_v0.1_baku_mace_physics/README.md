# Baku-MACE-Physics-QRF — Matbench `matbench_phonons` & `matbench_jdft2d`

Physics-informed interatomic-potential observables (`MACE-MP-0`) + quantile random forest (QRF) models for `matbench_phonons` and `matbench_jdft2d`.

## Transparent Pretraining Disclosure
Both models evaluate **label-free physical observables** using `MACE-MP-0`, which is pretrained on MPtrj (Materials Project DFT energies, forces, and stresses). MPtrj contains **zero** phonon frequency labels and **zero** 2D exfoliation energy labels, though its crystal structures come from Materials Project. This external MLIP pretraining is disclosed upfront in `info.json` and here.

## Official 5-Fold Results
- **`matbench_phonons`:** `20.0471 ± 0.7348 cm⁻¹` (`fold_0 = 20.6657`, `fold_1 = 20.3546`, `fold_2 = 20.8739`, `fold_3 = 19.2038`, `fold_4 = 19.1375`)
- **`matbench_jdft2d`:** `25.8163 ± 8.5755 meV/atom` (`fold_0 = 21.6089`, `fold_1 = 21.1229`, `fold_2 = 39.8525`, `fold_3 = 15.5751`, `fold_4 = 30.9220`)

## Method
- **`matbench_phonons` (`crys_phonons_v1.py`):** 844 vibrational-physics descriptors + finite-displacement `phonopy` harmonic phonon statistics computed from `MACE-MP-0` forces -> log-split ExtraTrees quantile forest predicting forest-weighted raw medians (MAE-optimal).
- **`matbench_jdft2d` (`opus_jdft_v5.py`):** Virtual 2D monolayer cleavage / re-stacking energy ($E_{\text{mono}} - E_{\text{restacked}}$) evaluated via `MACE-MP-0` + analytical Hamaker vdW and layered-crystal geometric descriptors -> QRF residual model (frozen + bit-exact reproduced).
