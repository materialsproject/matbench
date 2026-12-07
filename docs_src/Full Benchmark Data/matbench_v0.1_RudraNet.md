# matbench_v0.1: RudraNet

### Algorithm description: 

RudraNet is a family of materials property models based on shared-weight recursive refinement and supervision at intermediate steps. The descriptor-based variants use Magpie features, Mat2Vec embeddings, and attention followed by recursive MLP updates. The JDFT2D variant adds structural descriptors. The phonon variant applies periodic graph message passing and atom–composition attention inside the shared recursive loop.

#### Notes:
TRIADS/RudraNet V13A five-seed ensemble on matbench_steels: mean five-fold MAE 91.2028 MPa. Training was performed on Kaggle using one NVIDIA T4, reported under 20 minutes. Matminer loaded the dataset when Matbench was unavailable in Kaggle. The script uses five outer KFold partitions (shuffle=True, random_state=18012019), with inner validation holdouts; all 312 submitted sample IDs match the official partitioning. In the pinned inference environment, the additional Matminer descriptor calculation falls back to a 200-dimensional zero block for all 312 samples; the informative features are Magpie and Mat2Vec. Mat2Vec pretrained inputs are SHA-256 verified against the captured upstream assets, not a recovered historical Kaggle cache. See REPRODUCIBILITY.md for the archived source, numerical results, Matbench export validation and software details. Additional results use saved models evaluated on official Matbench folds: JDFT2D 35.8852 meV/atom (five-seed prediction ensemble), experimental band gap 0.33723 eV (single seed), and phonons 41.2513 cm⁻¹ (fixed eight-cycle Order-3 model). See REGRESSION_REPRODUCIBILITY.md for the added tasks.

Raw data download and example notebook available [on the matbench repo](https://github.com/hackingmaterials/matbench/tree/main/benchmarks/matbench_v0.1_RudraNet).

### References (in bibtex format): 

```
('@misc{tiwari2026triads,\n'
 ' author = {Rudra Tiwari},\n'
 ' title = {TRIADS: Tiny Recursive Information-Attention with Deep '
 'Supervision},\n'
 ' year = {2026},\n'
 ' doi = {10.5281/zenodo.19200579},\n'
 ' url = {https://doi.org/10.5281/zenodo.19200579},\n'
 ' note = {Research archive: https://github.com/Rtx09x/TRIADS}\n'
 '}\n'
 '@article{tshitoyan2019unsupervised,\n'
 ' title = {Unsupervised word embeddings capture latent knowledge from '
 'materials science literature},\n'
 ' author = {Tshitoyan, Vahe and others},\n'
 ' journal = {Nature},\n'
 ' year = {2019},\n'
 ' doi = {10.1038/s41586-019-1335-8}\n'
 '}')
```

### User metadata:

```
{}
```

### Metadata:

| tasks recorded | 4/13 |
|----------------|-------------------------------------|
| complete? | ✗ | 
| composition complete? | ✗ | 
| structure complete? | ✗ | 
| regression complete? | ✗ | 
| classification complete? | ✗ | 

### Software Requirements

```
{'additional_regression_replay': {'matbench': '0.6 at '
                                              '452090053f86ba2bdc3c949bebcdab8f57b5cde7',
                                  'packages': ['torch==2.3.1',
                                               'numpy==1.26.4',
                                               'pandas==2.2.2',
                                               'scipy==1.13.1',
                                               'scikit-learn==1.5.1',
                                               'pymatgen==2024.7.18',
                                               'matminer==0.9.3',
                                               'gensim==4.3.3',
                                               'matplotlib==3.9.4',
                                               'tqdm==4.66.4',
                                               'requests==2.32.5'],
                                  'python': '3.12'},
 'benchmark_export': 'Matbench source 6374ebf52d636d4f059daec170dc6f8ac7ca3a3a '
                     'on Python 3.12 (separate environment; 2026-11-15 '
                     'integration audit)',
 'inference': {'packages': ['torch==2.3.1',
                            'numpy==1.26.4',
                            'pandas==2.2.2',
                            'scipy==1.13.1',
                            'scikit-learn==1.5.1',
                            'pymatgen==2024.7.18',
                            'matminer==0.9.3',
                            'gensim==4.3.3',
                            'matplotlib==3.9.4',
                            'tqdm==4.66.4',
                            'huggingface_hub==0.24.7'],
               'python': '3.11'}}
```

### Task data:

#### `matbench_expt_gap`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.3298 | 0.8099 | 0.4166 | 5.6980 |
| fold_1 | 0.3596 | 0.8395 | 0.3753 | 6.3944 |
| fold_2 | 0.3447 | 0.8301 | 0.3580 | 6.1471 |
| fold_3 | 0.3258 | 0.8192 | 0.3495 | 9.4925 |
| fold_4 | 0.3263 | 0.8137 | 0.4001 | 6.8081 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.3372 | 0.3596 | 0.3258 | 0.0131 |
| rmse | 0.8225 | 0.8395 | 0.8099 | 0.0109 |
| mape* | 0.3799 | 0.4166 | 0.3495 | 0.0252 |
| max_error | 6.9080 | 9.4925 | 5.6980 | 1.3414 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_1 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_2 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_3 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_4 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |




#### `matbench_jdft2d`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 23.3969 | 49.5911 | 21.9995 | 328.0024 |
| fold_1 | 34.0853 | 79.6323 | 0.2425 | 422.3401 |
| fold_2 | 56.6294 | 157.8163 | 0.6224 | 867.7015 |
| fold_3 | 23.7463 | 46.2856 | 0.1873 | 321.8892 |
| fold_4 | 41.5681 | 159.6149 | 0.4850 | 1565.1674 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 35.8852 | 56.6294 | 23.3969 | 12.4030 |
| rmse | 98.5880 | 159.6149 | 46.2856 | 50.4536 |
| mape* | 4.7073 | 21.9995 | 0.1873 | 8.6475 |
| max_error | 701.0201 | 1565.1674 | 321.8892 | 476.4616 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_1 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_2 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_3 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_4 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |




#### `matbench_phonons`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 44.2238 | 89.4679 | 0.0755 | 951.1622 |
| fold_1 | 38.8996 | 63.7938 | 0.0736 | 450.7435 |
| fold_2 | 36.0449 | 66.7409 | 0.0658 | 502.9734 |
| fold_3 | 43.0233 | 80.5683 | 0.0880 | 600.6646 |
| fold_4 | 44.0650 | 83.6371 | 0.0782 | 602.6421 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 41.2513 | 44.2238 | 36.0449 | 3.2413 |
| rmse | 76.8416 | 89.4679 | 63.7938 | 9.9172 |
| mape* | 0.0762 | 0.0880 | 0.0658 | 0.0072 |
| max_error | 621.6371 | 951.1622 | 450.7435 | 174.7416 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_1 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_2 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_3 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |
| fold_4 | `{'inference': 'checkpoint replay', 'triads_source': '47ebe2202cfa1498fce8e8b3d6a04e321fa5589e'}` |




#### `matbench_steels`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 114.3248 | 197.3315 | 0.0727 | 1127.7518 |
| fold_1 | 81.4639 | 113.4375 | 0.0576 | 354.2149 |
| fold_2 | 80.5513 | 130.8272 | 0.0558 | 482.6379 |
| fold_3 | 90.4915 | 127.5304 | 0.0627 | 453.0268 |
| fold_4 | 89.1827 | 135.3460 | 0.0673 | 527.2985 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 91.2028 | 114.3248 | 80.5513 | 12.2271 |
| rmse | 140.8945 | 197.3315 | 113.4375 | 29.1539 |
| mape* | 0.0632 | 0.0727 | 0.0558 | 0.0062 |
| max_error | 588.9860 | 1127.7518 | 354.2149 | 275.3130 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{}` |
| fold_1 | `{}` |
| fold_2 | `{}` |
| fold_3 | `{}` |
| fold_4 | `{}` |




