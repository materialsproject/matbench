# matbench_v0.1: Composition hurdle CatBoost

### Algorithm description: 

Fold-local CPU CatBoost ensemble on stoichiometric elemental fractions and Magpie composition features. A binary positive-gap model gates a conditional positive-gap regressor. The resulting expected gap is averaged equally with a direct regressor.

#### Notes:
All five official folds. One fixed configuration, with no tuning against test fold labels. Code generated and run by OpenAI Codex.

Raw data download and example notebook available [on the matbench repo](https://github.com/hackingmaterials/matbench/tree/main/benchmarks/matbench_v0.1_codex_composition_hurdle).

### References (in bibtex format): 

```
['@article{Dunn2020, title={Benchmarking materials property prediction '
 'methods: the Matbench test set and Automatminer reference algorithm}, '
 'author={Dunn, Alexander and Wang, Qi and Ganose, Alex and Dopp, Daniel and '
 'Jain, Anubhav}, journal={npj Computational Materials}, year={2020}, '
 'doi={10.1038/s41524-020-00406-3}}',
 '@article{Ward2016, title={A general-purpose machine learning framework for '
 'predicting properties of inorganic materials}, author={Ward, Logan and '
 'Agrawal, Ankit and Choudhary, Alok and Wolverton, Christopher}, journal={npj '
 'Computational Materials}, year={2016}, doi={10.1038/npjcompumats.2016.28}}',
 '@inproceedings{Prokhorenkova2018, title={CatBoost: unbiased boosting with '
 'categorical features}, author={Prokhorenkova, Liudmila and Gusev, Gleb and '
 'Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey}, '
 'booktitle={Advances in Neural Information Processing Systems}, year={2018}}']
```

### User metadata:

```
{'ai_disclosure': 'Implemented by OpenAI Codex for weihaoyang',
 'fixed_configurations': 1,
 'method': 'Composition-only CatBoost hurdle ensemble'}
```

### Metadata:

| tasks recorded | 1/13 |
|----------------|-------------------------------------|
| complete? | ✗ | 
| composition complete? | ✗ | 
| structure complete? | ✗ | 
| regression complete? | ✗ | 
| classification complete? | ✗ | 

### Software Requirements

```
{'python': ['catboost==1.2.10',
            'matminer==0.10.1',
            'numpy==2.5.5',
            'pandas==2.3.3',
            'pymatgen==2026.10.24',
            'scikit-learn==1.9.1']}
```

### Task data:

#### `matbench_expt_gap`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.4222 | 0.7612 | 0.4022 | 4.9100 |
| fold_1 | 0.4355 | 0.7619 | 0.3365 | 5.7695 |
| fold_2 | 0.4843 | 0.9387 | 0.4737 | 9.6757 |
| fold_3 | 0.4214 | 0.7720 | 0.3885 | 4.7171 |
| fold_4 | 0.4460 | 0.7999 | 0.4800 | 6.0070 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.4419 | 0.4843 | 0.4214 | 0.0231 |
| rmse | 0.8067 | 0.9387 | 0.7612 | 0.0675 |
| mape* | 0.4162 | 0.4800 | 0.3365 | 0.0542 |
| max_error | 6.2159 | 9.6757 | 4.7171 | 1.7981 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'allow_writing_files': False, 'depth': 6, 'iterations': 350, 'l2_leaf_reg': 5, 'learning_rate': 0.07, 'random_seed': 20261203, 'thread_count': 6, 'verbose': False}` |
| fold_1 | `{'allow_writing_files': False, 'depth': 6, 'iterations': 350, 'l2_leaf_reg': 5, 'learning_rate': 0.07, 'random_seed': 20261203, 'thread_count': 6, 'verbose': False}` |
| fold_2 | `{'allow_writing_files': False, 'depth': 6, 'iterations': 350, 'l2_leaf_reg': 5, 'learning_rate': 0.07, 'random_seed': 20261203, 'thread_count': 6, 'verbose': False}` |
| fold_3 | `{'allow_writing_files': False, 'depth': 6, 'iterations': 350, 'l2_leaf_reg': 5, 'learning_rate': 0.07, 'random_seed': 20261203, 'thread_count': 6, 'verbose': False}` |
| fold_4 | `{'allow_writing_files': False, 'depth': 6, 'iterations': 350, 'l2_leaf_reg': 5, 'learning_rate': 0.07, 'random_seed': 20261203, 'thread_count': 6, 'verbose': False}` |




