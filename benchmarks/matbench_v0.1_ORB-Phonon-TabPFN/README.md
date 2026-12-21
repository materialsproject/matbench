# ORB-Phonon-TabPFN on matbench_phonons

A frozen interatomic potential is used as a physics engine, and a pretrained tabular model calibrates what it computes.

1. A frozen pretrained interatomic potential (ORB-v3-conservative-inf-omat, no training) relaxes each structure briefly at fixed cell, then phonopy builds finite-displacement force constants and the phonon density of states (DOS).
2. Three DOS proxies for the target (last DOS peak, maximum mesh frequency, 99th percentile frequency) are read from the DOS. They are computed without any target.
3. TabPFN v2 (pretrained, no fine-tuning) is applied to the three proxies plus 153 matminer descriptors.
4. Per official fold, the model is chosen by 5-fold inner CV on the training rows only among: a linear calibration of the proxies, direct TabPFN, and TabPFN on the residual of a single-proxy linear calibration. The residual model was chosen on all 5 folds.

Result: MAE 10.25 cm^-1 (folds 11.28 / 9.70 / 11.11 / 9.58 / 9.57).
For reference:
- the raw, unfitted q99 proxy used directly as the prediction: 16.86 (folds 18.42 / 16.48 / 17.19 / 16.23 / 15.98);
- the previous best (TabPFN-HYD-Universal-FT): 24.92 (folds 24.91 / 26.36 / 25.10 / 27.89 / 20.36).

The fitted rule is lower than the previous best on 5/5 folds (exact sign-flip p = 1/32, one-sided; 1/16 two-sided). This is an exploratory result: the target was compared with the proxies on all rows, test rows included, before the rule was written. PROTOCOL.md gives the full chronology, the rule, the training data of the potential, the compute, and an external blind validation on 806 crystals absent from matbench (PBEsol finite-displacement labels). There, the unfitted last-peak proxy reaches MAE 15.2 cm^-1 [12.8, 18.3] and the fitted rule 25.8, so the physics generalizes, while the fitted 10.25 is specific to the matbench PBE/DFPT label convention.

Reproduce (GPU needed for steps 2 and 3):
1. `python spike/s1_baseline.py matbench_phonons` (matminer features, writes `spike/out/matbench_phonons_matminer.parquet`)
2. `python spike/phys_phonons.py matbench_phonons` (proxies, about 37 min on one RTX 3060, writes `spike/out/matbench_phonons_phys_phonon.parquet`)
3. `python spike/phys_phonon_fit.py` (about 15 min, writes `spike/out/pred_phonons_physrule_fold{0..4}.json`)
4. `python record_results.py` (writes `results.json.gz` with the official matbench API)

The folder already contains the outputs of steps 1 to 3 (`spike/out/`), so step 4 alone reproduces `results.json.gz` on CPU.

Built with PriorLabs-TabPFN.
