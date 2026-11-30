# matbench_v0.1: TabPFN-HYD-Universal-FT

### Algorithm description: 

Unified material regression with target-independent descriptors, genuine TabPFN-v2/MLP gradient training and the same predeclared per-TRAIN 1206-recipe selection design. Three complete regression tasks. Built with PriorLabs-TabPFN.

#### Notes:
Three complete native five-fold tasks: phonons MAE24.924304469958248 cm^-1; refractive index (matbench_dielectric) MAE0.2564567309263447; experimental band gap MAE0.31707419178786395 eV. Each has270 inner gradient fits and5final trained models frozen before TEST inference. Own-TRAIN composition-group3fold selection with fixed ties; no adaptive shared-grid narrowing. Exact historical six-source snapshots retained per task: larger tasks change only fit timeout and job partitioning. Band gap has composition input only; its all370 option has missing structure slots, not observed crystal geometry. Prior JDFT2D exposure/correction and foundation limitations disclosed. Additional full1265GPU replay passed for phonons only; dielectric and gap provide full replay code/context with80TRAIN witnesses in their original fresh inference processes, no additional all-row replay claimed. Original task artifacts/predictions unchanged; this metadata-only native merge does not choose by score. Public release assets include all15full checkpoints/original freezes and target-free TEST replay contexts. Two declared modulus tasks remain planned and will be reported regardless of score: shear has a retained incomplete-epoch compute failure before any TEST score, and bulk training has not started. No automatic GPU retry was performed. No13-task completion or official first-place claim.

Raw data download and example notebook available [on the matbench repo](https://github.com/hackingmaterials/matbench/tree/main/benchmarks/matbench_v0.1_TabPFN_HYD_Universal_FT).

### References (in bibtex format): 

```
('@article{dunn2020matbench,\n'
 ' title={Benchmarking materials property prediction methods: the Matbench '
 'test set and Automatminer reference algorithm},\n'
 ' author={Dunn, Alexander and Wang, Qi and Ganose, Alex and Dopp, Daniel and '
 'Jain, Anubhav},\n'
 ' journal={npj Computational Materials}, volume={6}, pages={138}, '
 'year={2020}, doi={10.1038/s41524-020-00406-3}}\n'
 '@article{hollmann2025tabpfn,\n'
 ' title={Accurate predictions on small data with a tabular foundation '
 'model},\n'
 ' author={Hollmann, Noah and Muller, Samuel and Purucker, Lennart and '
 'Krishnakumar, Arjun and Korfer, Max and Hoo, Shi Bin and Schirrmeister, '
 'Robin Tibor and Hutter, Frank},\n'
 ' journal={Nature}, volume={637}, pages={319--326}, year={2025}, '
 'doi={10.1038/s41586-024-08328-6}}\n'
 '@article{ward2018matminer,\n'
 ' title={Matminer: An open source toolkit for materials data mining}, '
 'author={Ward, Logan and others},\n'
 ' journal={Computational Materials Science}, volume={152}, pages={60--69}, '
 'year={2018}, doi={10.1016/j.commatsci.2018.05.018}}\n'
 '@article{pedregosa2011scikit,\n'
 ' title={Scikit-learn: Machine Learning in Python}, author={Pedregosa, Fabian '
 'and others},\n'
 ' journal={Journal of Machine Learning Research}, volume={12}, '
 'pages={2825--2830}, year={2011}}\n')
```

### User metadata:

```
{'algorithm': 'TabPFN-HYD-Universal-FT',
 'attribution': 'Built with PriorLabs-TabPFN',
 'limitations': 'Transferred steel/JDFT2D method, including disclosed '
                'historical JDFT2D design exposure; not pristine blind '
                'pretraining. Host interruptions and exact scientific source '
                'snapshots disclosed.',
 'no_TEST_based_candidate_or_task_selection': True,
 'publication_scope': 'Three completed tasks, explicit user publication-timing '
                      'amendment; two remaining tasks continue.',
 'task_provenance': {'matbench_dielectric': {'original_freeze_sha256': 'd32ca0d0557996401b340a27c8e5e3e80fa07cf9b329c241354283b000030a02',
                                             'original_protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89',
                                             'original_result_sha256': '2da6f93c74b33472573c3cd6a77c0c2476b9eb878ab4a2e9ff8480e53035a5e3'},
                     'matbench_expt_gap': {'original_freeze_sha256': '19921f1768495ad17298b9addecec4bd185efe034970729ce1a06956458bff5a',
                                           'original_protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e',
                                           'original_result_sha256': 'baa0d5d2bb2a158e5033f925b277f01941642632af60776fafa788d87ca979de'},
                     'matbench_phonons': {'original_freeze_sha256': '87a42a01bcc53e1b2c9a406a63255d4468f4f428ee96eb5488d4b0154a669b8f',
                                          'original_protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d',
                                          'original_result_sha256': 'a4a0d5625fe91635ed0172694335a1d82cc88cb6c43dd926a1c2aecf0b033207'}}}
```

### Metadata:

| tasks recorded | 3/13 |
|----------------|-------------------------------------|
| complete? | ✗ | 
| composition complete? | ✗ | 
| structure complete? | ✗ | 
| regression complete? | ✗ | 
| classification complete? | ✗ | 

### Software Requirements

```
{'python': ['numpy==2.5.4',
            'scikit-learn==1.9.1',
            'scipy==1.18.1',
            'joblib==1.6.0',
            'threadpoolctl==3.7.0',
            'tabpfn==9.2.0',
            'torch==2.13.0',
            'matminer==0.10.1',
            'pymatgen==2026.10.24',
            'matbench @ '
            'git+https://github.com/materialsproject/matbench.git@35f88110a51adf817a53515780d99fc34f614bf8']}
```

### Task data:

#### `matbench_dielectric`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.1543 | 0.6451 | 0.0492 | 14.7374 |
| fold_1 | 0.2214 | 1.0497 | 0.0688 | 20.4604 |
| fold_2 | 0.3779 | 2.9387 | 0.0690 | 59.1551 |
| fold_3 | 0.2597 | 2.2930 | 0.0437 | 52.7286 |
| fold_4 | 0.2691 | 1.6091 | 0.0725 | 28.0958 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.2565 | 0.3779 | 0.1543 | 0.0729 |
| rmse | 1.7071 | 2.9387 | 0.6451 | 0.8282 |
| mape* | 0.0606 | 0.0725 | 0.0437 | 0.0118 |
| max_error | 35.0355 | 59.1551 | 14.7374 | 17.7054 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e4-median', 'key': 'ft-all370-s5-e8-...` |
| fold_1 | `{'protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s5-e4-...` |
| fold_2 | `{'protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s5-e8-...` |
| fold_3 | `{'protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s5-e4-...` |
| fold_4 | `{'protocol_sha256': '10eca18edb645cd6e28e9746d08854332565bdaeff5e1ac29432c23a31e2bb89', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s0-e8-...` |




#### `matbench_expt_gap`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.2851 | 0.7159 | 0.3217 | 6.3803 |
| fold_1 | 0.3262 | 0.8103 | 0.2776 | 6.4007 |
| fold_2 | 0.3512 | 0.9574 | 0.3993 | 11.0976 |
| fold_3 | 0.3135 | 0.8298 | 0.3250 | 6.8250 |
| fold_4 | 0.3093 | 0.8019 | 0.3481 | 6.8025 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.3171 | 0.3512 | 0.2851 | 0.0216 |
| rmse | 0.8231 | 0.9574 | 0.7159 | 0.0777 |
| mape* | 0.3343 | 0.3993 | 0.2776 | 0.0397 |
| max_error | 7.5012 | 11.0976 | 6.3803 | 1.8082 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s3-e8-median', 'kind': 'fin...` |
| fold_1 | `{'protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s4-e8-median', 'kind': 'fin...` |
| fold_2 | `{'protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s4-e8-median', 'kind': 'fin...` |
| fold_3 | `{'protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-composition260-s3-e8-median', 'kin...` |
| fold_4 | `{'protocol_sha256': '0595680a838fe4c5d6fb0594914964afa6f0cb57b9efae440e302f6167e8f06e', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s3-e8-median', 'kind': 'fin...` |




#### `matbench_phonons`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 24.9127 | 50.8311 | 0.0435 | 524.3605 |
| fold_1 | 26.3616 | 60.1627 | 0.0492 | 666.8364 |
| fold_2 | 25.0964 | 47.0388 | 0.0516 | 269.3319 |
| fold_3 | 27.8890 | 60.9917 | 0.0519 | 480.0744 |
| fold_4 | 20.3618 | 35.9765 | 0.0434 | 298.4002 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 24.9243 | 27.8890 | 20.3618 | 2.5180 |
| rmse | 51.0002 | 60.9917 | 35.9765 | 9.2219 |
| mape* | 0.0479 | 0.0519 | 0.0434 | 0.0038 |
| max_error | 447.8007 | 666.8364 | 269.3319 | 147.6829 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s4-e8-median', 'kind': 'fin...` |
| fold_1 | `{'protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s4-e8-median', 'kind': 'fin...` |
| fold_2 | `{'protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e4-median', 'key': 'ft-all370-s1-e4-...` |
| fold_3 | `{'protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s0-e4-...` |
| fold_4 | `{'protocol_sha256': '963451f78e439f74d31b80b0d00f99ca34153769c91f293d1a79bb9a97a5173d', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s0-e8-median', 'kind': 'fin...` |




