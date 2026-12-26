# Protocol and disclosure: ORB-Phonon-TabPFN (matbench_phonons)

This file states what was done, in what order, and what is not clean. The statistics reported are exploratory, not confirmatory.

## 1. Chronology
- The three proxies (last_peak, wmax_mesh, q99) and the matminer features were computed without any target.
- Before the fitted rule was written, the target was viewed against FOUR proxies on all 1265 rows, test rows included, with no fitting. The MAE of each proxy used unchanged as the prediction was: last_peak 24.73, wmax_mesh 19.65, q99 16.86, wmax_gamma 41.16. Three proxies were kept (last_peak, wmax_mesh, q99) and wmax_gamma was excluded.
- The rule (section 2) was then written, its code was hash-locked, and it was run once. No variant of it was run before the result was recorded.
- An earlier, unrelated embedding-based pipeline (frozen potential embeddings plus matminer, TabPFN) was also scored on these folds and gave 31.11. It is not part of this submission.
- Consequence: the comparisons below (raw proxy, previous best, sign-flip p = 1/32 over 5 folds) are descriptive. They do not account for the target having been seen against the proxies, and they should not be read as confirmatory tests.

## 2. The rule (Amendment D, pre-registered 2026-12-21, written before any fitted score of it)
**Disclosure.** Before this rule was written, the three proxies below were viewed descriptively on all 1265 rows, test rows included (no fitting): Spearman 0.998 for last_peak, and MAE when used unchanged as predictions of 24.73 (last_peak), 19.65 (wmax_mesh), 16.86 (q99). A fourth proxy (wmax_gamma, MAE 41.16) was also viewed and is excluded. This rule is reported whatever its score.

**Inputs.** The proxies last_peak, wmax_mesh and q99 from `spike/out/matbench_phonons_phys_phonon.parquet`, computed with the frozen ORB-v3-conservative-inf-omat by finite displacements on the given structures, with no target information. The matminer features (153 columns, `spike/s1_baseline.py`) are Magpie, stoichiometry, valence orbital, density and symmetry descriptors.

**Rule.** `spike/phys_phonon_fit.py`. For each official fold, three candidates are scored by 5-fold inner CV on the training rows only: (i) a linear calibration of the three proxies; (ii) TabPFN v2 (8 estimators, median output) on proxies plus matminer; (iii) TabPFN v2 on the residual from the single-proxy linear calibration whose proxy has the lowest MAE on the training rows. The lowest mean inner MAE wins, is refit on all training rows and predicts the test rows. Seed 0, no other choices, and no further variants of this rule were run before the result was reported.

**Comparator.** 24.92, the previous best on the board of 2026-12-21 (TabPFN-HYD-Universal-FT). Paired fold-level sign-flip test, reported as exploratory given the disclosure above.

**Outcome.** The residual candidate (iii) had the lowest inner MAE on all 5 folds (inner MAE lin / tpf / res, fold 0: 15.54 / 12.33 / 10.70; fold 1: 16.47 / 12.93 / 10.97; fold 2: 15.53 / 12.07 / 10.89; fold 3: 16.46 / 12.44 / 11.06; fold 4: 16.59 / 12.98 / 11.25; the full record is `spike/out/phys_phonon_fit_0_1_2_3_4.json`). Test MAE 11.28, 9.70, 11.11, 9.58, 9.57, mean 10.248. The residual model was therefore chosen on all 5 folds, by inner CV and not by test scores.

## 3. Training data of the potential
- Per the ORB-v3 paper, the `-omat` checkpoint was trained on the OMat24 AIMD subset (energies, forces and stresses; no phonon labels).
- OMat24 AIMD started from relaxed Alexandria structures. An overlap check against Alexandria PBE 3D (snapshot 2023.12.29, 4,489,295 entries scanned) matched 1263 of the 1265 matbench_phonons structures. The check therefore cannot separate seen from unseen crystals (only 2 are unmatched, too few for any comparison).
- Implicit supervision of force constants through forces is acknowledged: forces are first derivatives of the energy surface, and the second derivatives (force constants) are not trained on but are constrained by them.
- The target (the last phonon DOS peak from DFPT calculations) is not a training label of that checkpoint.

## 4. Compute
- Proxy calculation: 1265 structures, mean 1.79 s per structure on one RTX 3060 (about 37 min in total, sum of per-structure times 37.8 min), 0 failures, peak memory 2.3 GB, peak GPU memory about 1.2 GB. No structure used the large-cell fallback.
- Settings: fixed-cell LBFGS (fmax 0.01 eV/A, at most 20 steps, reverted if atoms moved more than 0.3 A), phonopy with 0.01 A displacements in a supercell about 10 A high (at most 128 atoms), Gamma-centred 12x12x12 mesh, DOS on a 1 cm^-1 grid with Gaussian sigma 5 cm^-1.
- Fitting: about 170 s per fold (inner CV plus final fit) on the same GPU.
- Data-quality flags, all kept in the data and none filtered: 55 rows with an imaginary-frequency fraction above 1%, 13 severe instabilities, 19 relaxations that did not converge within 20 steps.

## 5. Files and hashes
SHA-256 of the ORIGINAL files that were run:

| file | sha256 |
|---|---|
| spike/phys_phonon_fit.py | 22925478ac24e70eb0cc5b67f42381c07b73c8941d34d709900d9ad5abe8d1e4 |
| spike/out/matbench_phonons_phys_phonon.parquet | c17a948553ce82300f7d186d2ddefd555d506abb0353cabbaef1f840bb8dd651 |
| spike/out/matbench_phonons_matminer.parquet | 3e3ec5d6e980eef61445166c61172dc9c33f41b653f5c8c6f9e703bc95118f50 |
| spike/phys_common.py | 47b0510cf6bacf891b50d526274073a43ecea387719b8e15d0434fc6adec55fa |
| spike/phys_phonons.py | 2a587a2d451254f35a506797bf0689f7520cfdac3ab391905fd2dcb3499f1d1b |
| spike/s1_baseline.py | e2171c9a3475967c020532671d4375b50b97984ff01b269c021cbba8bd1c75ad |

In this folder, `phys_phonon_fit.py` and the two parquet files are byte-identical to the originals. `phys_common.py`, `phys_phonons.py` and `s1_baseline.py` differ from the originals only in comments and docstrings (internal document references removed); their hashes here are:

| file | sha256 |
|---|---|
| spike/phys_common.py | b46b2b9e4a5283e853f925bc693bdd1f0857b1d62310cf60766e788c73b5547f |
| spike/phys_phonons.py | 903399332a610e068d1780343163ba71ac9d7b3f8bdfa730e26dad3e4ddbbef2 |
| spike/s1_baseline.py | 3dd00a59a203ea64d33532f24d9cda43a5dc5c7e6581a4893578f70401ab0fdf |

`record_results.py` orders each fold's predictions exactly like `task.get_test_data(fold)` and records them with `task.record(fold, predictions)`. The scores it computes: mean MAE 10.248, folds 11.28 / 9.70 / 11.11 / 9.58 / 9.57.

## 6. Results table
| | mean MAE | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|---|
| ORB-Phonon-TabPFN (fitted rule, this submission) | 10.25 | 11.28 | 9.70 | 11.11 | 9.58 | 9.57 |
| raw unfitted q99 proxy | 16.86 | 18.42 | 16.48 | 17.19 | 16.23 | 15.98 |
| previous best, TabPFN-HYD-Universal-FT | 24.92 | 24.91 | 26.36 | 25.10 | 27.89 | 20.36 |

Lower than the previous best on 5/5 folds; exact sign-flip p = 1/32 (one-sided; two-sided 1/16). Exploratory, see section 1.

## 7. External blind validation
**Done once, after freezing.** Set: a seeded random sample of 1284 of the 10,034 entries of the MDR phonon database (Togo, NIMS; CC BY 4.0), computed with VASP/PBEsol by finite displacements. Crystals that match any matbench_phonons structure (pymatgen StructureMatcher, primitive cells) were removed (138), as were cells over 40 sites (285) and dynamically unstable references (55), leaving 806. The target uses the same last-DOS-peak rule, applied to the reference DOS. The proxy definitions, the calibrations (fitted on matbench_phonons only), the full fitted rule trained on all 1265 matbench_phonons rows, and the metric were hash-locked before any proxy was computed on this set. It was scored once.

| Predictor on the 806 external crystals | MAE (cm^-1) | 95% bootstrap CI |
|---|---|---|
| raw last_peak (no fitting) | 15.2 | [12.8, 18.3] |
| raw q99 (no fitting) | 19.3 | [17.1, 22.1] |
| raw wmax_mesh (no fitting) | 32.9 | [29.8, 36.9] |
| linear calibration on q99, fitted on matbench | 22.0 | [19.9, 24.6] |
| linear calibration on 3 proxies, fitted on matbench | 23.4 | [21.1, 26.5] |
| full fitted rule, trained on matbench | 25.8 | [23.7, 28.4] |
| constant (matbench median) | 417.1 | [383.5, 454.0] |

Interpretation. The physics generalizes: the unfitted proxies computed with the frozen potential reach 15-19 cm^-1 on crystals absent from matbench_phonons, labelled by a different code, functional and method. The fitted 10.25 is specific to the matbench_phonons label convention (PBE, DFPT): on the PBEsol finite-displacement labels the fitted rule (25.8) is worse than the raw proxy, because the supervised correction learns offsets tied to that convention (functional, and LO-TO treatment among others). Fifty-five dynamically unstable reference crystals and 285 crystals over 40 sites were excluded, so the set under-represents hard cases.
