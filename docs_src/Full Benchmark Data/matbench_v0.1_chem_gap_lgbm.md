# matbench_v0.1: ChemGapLGBM

### Algorithm description: 

A composition-only two-stage LightGBM model for the matbench_expt_gap task. Each formula is converted to 132 Magpie features, 118 elemental fractions, and 23 additional stoichiometric, valence-orbital, ionic-property, band-center, atomic-orbital, and Meredig features. A LightGBM classifier estimates the probability of a positive gap. A LightGBM regressor trained on positive-gap rows estimates its size. The prediction is their product, with the regression output clipped at zero. For each of the five official MatBench folds, only that fold's training data is used to choose num_leaves in {15,31} and n_estimators in {300,700}, using a seeded, stratified 20% inner validation split and MAE. The selected configuration is refitted on the full training fold. The submission code also runs three fixed ablations. These components are established methods, applied here in a compact task-specific pipeline.

#### Notes:
Single-task composition-only submission, 4,604 examples and five official folds. Mean MAE 0.287038947449507 eV. Training ran on Trisol job 2130291504751583232 using CPU LightGBM within a one-A100 instance. Input data SHA-256: 783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2. Earlier RF and CatBoost candidates were scored on these same official folds, and their held-out error analysis informed this design. The four-cell comparison was then fixed before its official-fold scores were viewed. Hyperparameter selection remained inside each outer training fold. No external materials property labels or DFT data were used. The uploaded run_matrix.py writes all four ablations, and the rich_hurdle/results.json.gz it generates is the result in this directory.

Raw data download and example notebook available [on the matbench repo](https://github.com/hackingmaterials/matbench/tree/main/benchmarks/matbench_v0.1_chem_gap_lgbm).

### References (in bibtex format): 

```
['@article{Dunn2020,author={Alexander Dunn and Qi Wang and Alex Ganose and '
 'Daniel Dopp and Anubhav Jain},title={Benchmarking materials property '
 'prediction methods: the Matbench test set and Automatminer reference '
 'algorithm},journal={npj Computational '
 'Materials},volume={6},pages={138},year={2020},doi={10.1038/s41524-020-00406-3}}',
 '@article{Zhuo2018,author={Ya Zhuo and Aria Mansouri Tehrani and Jakoah '
 'Brgoch},title={Predicting the Band Gaps of Inorganic Solids by Machine '
 'Learning},journal={The Journal of Physical Chemistry '
 'Letters},volume={9},pages={1668--1673},year={2018},doi={10.1021/acs.jpclett.8b00124}}',
 '@article{Ward2016,author={Logan Ward and Ankit Agrawal and Alok Choudhary '
 'and Christopher Wolverton},title={A general-purpose machine learning '
 'framework for predicting properties of inorganic materials},journal={npj '
 'Computational '
 'Materials},volume={2},year={2016},doi={10.1038/npjcompumats.2016.28}}',
 '@inproceedings{Ke2017,author={Guolin Ke and Qi Meng and Thomas Finley and '
 'Taifeng Wang and Wei Chen and Weidong Ma and Qiwei Ye and Tie-Yan '
 'Liu},title={LightGBM: A Highly Efficient Gradient Boosting Decision '
 'Tree},booktitle={Advances in Neural Information Processing '
 'Systems},volume={30},year={2017}}']
```

### User metadata:

```
{}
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
{'python': ['matbench==0.6',
            'matminer==0.10.1',
            'lightgbm==4.6.0',
            'numpy==2.4.6',
            'pandas==2.3.3',
            'scikit-learn==1.9.1',
            'pymatgen==2026.10.24',
            'scipy==1.17.1'],
 'python_version': '3.11.18'}
```

### Task data:

#### `matbench_expt_gap`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.2773 | 0.6320 | 0.3299 | 5.8902 |
| fold_1 | 0.2817 | 0.6550 | 0.2748 | 6.3998 |
| fold_2 | 0.3054 | 0.7108 | 0.3715 | 7.2887 |
| fold_3 | 0.2843 | 0.7083 | 0.3313 | 6.5024 |
| fold_4 | 0.2864 | 0.7083 | 0.3567 | 6.7980 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.2870 | 0.3054 | 0.2773 | 0.0097 |
| rmse | 0.6829 | 0.7108 | 0.6320 | 0.0330 |
| mape* | 0.3328 | 0.3715 | 0.2748 | 0.0330 |
| max_error | 6.5758 | 7.2887 | 5.8902 | 0.4613 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'device': 'cpu', 'features': 'rich', 'fold': 0, 'inner_mae': 0.2977068241640305, 'mode': 'hurdle', 'n_estimators': 700, 'num_leaves': 31}` |
| fold_1 | `{'device': 'cpu', 'features': 'rich', 'fold': 1, 'inner_mae': 0.31395142336865856, 'mode': 'hurdle', 'n_estimators': 700, 'num_leaves': 31}` |
| fold_2 | `{'device': 'cpu', 'features': 'rich', 'fold': 2, 'inner_mae': 0.2882066618479697, 'mode': 'hurdle', 'n_estimators': 700, 'num_leaves': 31}` |
| fold_3 | `{'device': 'cpu', 'features': 'rich', 'fold': 3, 'inner_mae': 0.29786895904907873, 'mode': 'hurdle', 'n_estimators': 700, 'num_leaves': 31}` |
| fold_4 | `{'device': 'cpu', 'features': 'rich', 'fold': 4, 'inner_mae': 0.30447652940278336, 'mode': 'hurdle', 'n_estimators': 700, 'num_leaves': 31}` |




