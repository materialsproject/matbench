# SV1 and data provenance

SV1 is our frozen harmonic response model. It maps a periodic structure to the coefficients of a quadratic displacement energy. Three density layers collect scalar and angular messages. An internal-coordinate head represents bond extension and changes in bond-angle cosines, with coupling between neighboring centers. The resulting linear response predicts forces for opposite small displacements. No DFT calculation is required at inference.

The included numeric state is the exact external checkpoint at step 51,858, exported to NumPy arrays without optimizer state or pickled objects. It has 1,391,707 state entries counting tensor elements and buffers. See `sv1.py`, `geometry.py` and `response.py`. The four-stage lineage in `pretraining.json` includes the original parent and input hashes, stage budgets and hyperparameters. The external checkpoint is a fixed input to the benchmark. Rebuilding the upstream raw databases or training this checkpoint from scratch is outside the benchmark scripts. We provide training code for the downstream method.

## External training set

| Stage | Inputs and objective | Epochs |
|---|---|---:|
| Density model | MatPES PBE, energy and forces | 100 |
| Local harmonic response | Matched external structures and force-constant responses | 80 |
| Coupled response | Additional cross-center stretch interactions | 40 |
| SV1 | Response training with an upper-mode frequency constraint | 40 |

- [MatPES v2025.3](https://huggingface.co/datasets/materialyze/matpes/tree/v2025.3) supplied 309,123 PBE frames for 85,289 distinct material identifiers.
- Our paired response data use PBE input geometries with matched PBEsol force-constant supervision. They contain 15,415 materials from [Materials Project / Pheasy v1.2](https://doi.org/10.5281/zenodo.24510482) and 3,417 from the [Alexandria phonon benchmark](https://alexandria.icams.rub.de/data/phonon_benchmark/). Multiple translations or perturbations of a parent are not new materials. There are 18,832 distinct training parents and 15,305 of them occur in the MatPES set. These are external auxiliary training data.
- The union has 88,816 material IDs in 34,801 distinct chemical systems. `external_ids.csv.gz` is the actual training roster with source flags. `external_dev.csv.gz` lists the broader development partition for those sources (4,875 material IDs). Upstream checkpoints were evaluated using a separate external development panel of 530 crystals. We do not release any third-party structures, frame labels or raw spectra in these rosters.
- Before pretraining, all benchmark MP IDs and their entire element sets were excluded from every upstream training and development source. For example, an A-B-O test compound excludes every compound with exactly those three elements. This is a negative exclusion list, independent of the peak values. `audit.py` directly compares element sets against the official inputs. ID correspondence was also checked internally. Matbench's public inputs use task row IDs so the independent check in the script uses the stricter chemical-system criterion.
- No Orb, MACE or Atom-JEPA parameters, embeddings or predicted forces initialize SV1. Anonymous structural prototypes can overlap. [MatPES describes upstream structure generation](https://matpes.ai/about) that used other models. We do not assert that every tool used to generate candidate structures was itself trained without exposure. Our exclusion claim covers the material lists for the actual SV1 pretraining and development sets.
- Some development work in the wider project inspected the public benchmark and the original reference spectra. In particular, a historical phonon DOS grid and broadening were inferred in part from reference data. Their use or removal is described for the individual method. These are retrospective evaluations on a public task. No claim of a previously blind challenge is made.

## Checkpoint selection and retrospective risk

**All methods here inherit an indirect development dependency.** The external material exclusions above still hold. On 23 December 2026 the upstream comparison used 530 external crystals in 313 chemical systems. Its 55 candidates included individual models and combinations. Both their predicted and reference frequencies were read with a Gaussian width of 2.97 cm⁻¹ and a spacing of 1 cm⁻¹. We traced those settings to earlier investigations of reference spectra on the public task. The external wave-vector grid used approximately 30,000 divided by the primitive-cell atom count as its total number of points. The historical task reconstruction used a different grid.

No official peak label was used as a label in that external panel. However, task-informed settings entered the metric used to choose an upstream checkpoint. Even a downstream method that never computes a spectrum shares this risk. Training-fold isolation and subsequent freezing cannot establish that the full development process was blind. Eligibility is for the maintainers to assess.

### What the retrospective check measures

We verified the original 55 archived tables and decision, then repeated the decision on the same 530 crystals while holding geometry, forces, external reference frequencies, wave vectors, weights and measured costs fixed. The primary sensitivity check reread both sets of frequencies with a Gaussian width of 0.1 THz and a frequency step of 0.01 THz. We also report two alternative criteria independent of the DOS peak rule. The checks do not replace the selected model or change any prediction. No task targets were needed for these checks.

The original rule finds the smallest mean error, resamples the chemical systems 10,000 times with seed 17 and keeps candidates whose lower 95% percentile bound for excess error is at most zero. The candidate with the smallest measured cost wins, with mean error breaking a tie. Cost sums the median durations for the constituent configurations in a shared timing run. Each crystal has the same weight. The intervals describe the historical decision rule and do not establish equivalence or correct for choosing among many candidates.

| External criterion | SV1 mean | Lowest mean | SV1 excess, 95% interval | Choice under the rule |
|---|---:|---:|---|---|
| Historical peak MAE (cm⁻¹) | 15.6981 | 14.4811 | [-0.1118, 2.6594] | `br_fp_sv1e40` |
| Reread peak MAE (cm⁻¹) | 15.9085 | 14.3477 | [0.4157, 2.8023] | `br_fp_sp50` |
| Relative force error | 0.1632 | 0.1450 | [0.0158, 0.0208] | `br_fp_hqm` |
| Upper band-edge MAE (cm⁻¹) | 15.6462 | 14.5145 | [0.0426, 2.2957] | `br_fp_sp50` |

The historical rule selects `br_fp_sp50` under the alternate readout, a different candidate from the checkpoint used here. The other two error definitions select different candidates.

This check isolates sensitivity to the spectral readout for a fixed candidate pool. It cannot reconstruct a study with no prior benchmark knowledge. In particular, prior feedback may have shaped which candidates and tasks were considered. The original choice remains br_fp_sv1e40 at step 51,858. See checkpoint_selection.json for all 220 aggregate entries, uncertainty bounds and artifact digests. Run check_selection.py to verify the decisions from those aggregates. Recomputing the tables from scratch would also require the upstream candidate forces and external reference frequencies, which are not included.

## Reuse

The source files and numeric model parameters in this folder are supplied by the SV1 Phonons Team for reproducibility. Please cite the algorithms and data sources above and the Matbench study. External source datasets remain subject to their own terms.
