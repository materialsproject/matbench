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

## Reuse

The source files and numeric model parameters in this folder are supplied by the SV1 Phonons Team for reproducibility. Please cite the algorithms and data sources above and the Matbench study. External source datasets remain subject to their own terms.
