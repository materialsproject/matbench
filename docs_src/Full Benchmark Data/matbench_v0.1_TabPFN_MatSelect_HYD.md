# matbench_v0.1: TabPFN-MatSelect-HYD

### Algorithm description: 

Materials property prediction with TabPFN and fold-specific selection using only training data. Seven regression and two binary classification tasks. Built with PriorLabs-TabPFN

#### Notes:
Extends #437 under a proposed new display name. All three original task records are unchanged. The steels result is the uncalibrated unified model, distinct from #407. Corrected JDFT2D from #435 is the original implementation of the regression protocol. Historical fold 0 exposure remains disclosed. Classification outputs are probabilities. One glass inner fit used a different PyTorch environment. Partial benchmark coverage.

Raw data download and example notebook available [on the matbench repo](https://github.com/hackingmaterials/matbench/tree/main/benchmarks/matbench_v0.1_TabPFN_MatSelect_HYD).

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
{'algorithm': 'TabPFN-MatSelect-HYD',
 'attribution': 'Built with PriorLabs-TabPFN',
 'framework': 'MatSelect-HYD',
 'jdft2d_origin': 'Corrected #435, unchanged. Prior fold 0 development '
                  'affected the design. Historical exposure remains.',
 'original_result_sha256': {'matbench_dielectric': '2da6f93c74b33472573c3cd6a77c0c2476b9eb878ab4a2e9ff8480e53035a5e3',
                            'matbench_expt_gap': 'baa0d5d2bb2a158e5033f925b277f01941642632af60776fafa788d87ca979de',
                            'matbench_expt_is_metal': '59a05b3d60d8a0f767f399eb198f425c09988f648b803b48fd4e2eda9ce6e424',
                            'matbench_glass': '1d0037b175d0399632524621d1257dfecdd1af1dfa68adc4bfbe97a6641f8718',
                            'matbench_jdft2d': 'dae42e0af5c98cdd1c8502579beffb09cc7088e0f084981e73c78765a78060e4',
                            'matbench_log_gvrh': 'b0bc8e08b2bd5a00cd3dbbf0274c18b4ec1dcd51f3f14811397a763ce31d2fe3',
                            'matbench_log_kvrh': '899ad2ea7d931d836b5fb80d7faa44aee59fa3a57c370cfb6ae591c017087085',
                            'matbench_phonons': 'a4a0d5625fe91635ed0172694335a1d82cc88cb6c43dd926a1c2aecf0b033207',
                            'matbench_steels': '25c927511d9fa0516f1d7a7b512335b17d2b1f41b7ea8d4847fca9e6ee50639a'},
 'previous_name': 'TabPFN-HYD-Universal-FT'}
```

### Metadata:

| tasks recorded | 9/13 |
|----------------|-------------------------------------|
| complete? | ✗ | 
| composition complete? | ✓ | 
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




#### `matbench_expt_is_metal`

Probability ROC AUC below is recomputed from the original saved positive-class probabilities. Balanced accuracy, accuracy and F1 use p > 0.5. Predictions are aligned by sample ID with official test labels. Statistics are unweighted five-fold means and population standard deviations (ddof=0).

[Classification score audit and file provenance (JSON)](../static/classification_scores.json)

###### Fold scores

| fold | accuracy | balanced accuracy | f1 | probability ROC AUC |
|------|------|------|------|------|
| fold_0 | 0.9320 | 0.9320 | 0.9316 | 0.9817 |
| fold_1 | 0.9268 | 0.9268 | 0.9258 | 0.9769 |
| fold_2 | 0.9228 | 0.9228 | 0.9224 | 0.9786 |
| fold_3 | 0.9248 | 0.9249 | 0.9256 | 0.9815 |
| fold_4 | 0.9217 | 0.9218 | 0.9231 | 0.9738 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| accuracy | 0.9256 | 0.9320 | 0.9217 | 0.0036 |
| balanced accuracy | 0.9256 | 0.9320 | 0.9218 | 0.0036 |
| f1 | 0.9257 | 0.9316 | 0.9224 | 0.0032 |
| probability ROC AUC | 0.9785 | 0.9817 | 0.9738 | 0.0030 |

<details><summary>Original stored classification scores (historical)</summary>
<p>These values reproduce the original submission artifact. Older stored <code>rocauc</code> values may reflect thresholded decisions, whose AUC equals balanced accuracy; they must not be interpreted as the recomputed probability ROC AUC above.</p>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>fold</th>
      <th>accuracy</th>
      <th>balanced_accuracy</th>
      <th>f1</th>
      <th>stored rocauc (historical)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>fold_0</td>
      <td>0.9320</td>
      <td>0.9320</td>
      <td>0.9316</td>
      <td>0.9817</td>
    </tr>
    <tr>
      <td>fold_1</td>
      <td>0.9268</td>
      <td>0.9268</td>
      <td>0.9258</td>
      <td>0.9769</td>
    </tr>
    <tr>
      <td>fold_2</td>
      <td>0.9228</td>
      <td>0.9228</td>
      <td>0.9224</td>
      <td>0.9786</td>
    </tr>
    <tr>
      <td>fold_3</td>
      <td>0.9248</td>
      <td>0.9249</td>
      <td>0.9256</td>
      <td>0.9815</td>
    </tr>
    <tr>
      <td>fold_4</td>
      <td>0.9217</td>
      <td>0.9218</td>
      <td>0.9231</td>
      <td>0.9738</td>
    </tr>
  </tbody>
</table><table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>metric</th>
      <th>mean</th>
      <th>max</th>
      <th>min</th>
      <th>std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>accuracy</td>
      <td>0.9256</td>
      <td>0.9320</td>
      <td>0.9217</td>
      <td>0.0036</td>
    </tr>
    <tr>
      <td>balanced_accuracy</td>
      <td>0.9256</td>
      <td>0.9320</td>
      <td>0.9218</td>
      <td>0.0036</td>
    </tr>
    <tr>
      <td>f1</td>
      <td>0.9257</td>
      <td>0.9316</td>
      <td>0.9224</td>
      <td>0.0032</td>
    </tr>
    <tr>
      <td>stored rocauc (historical)</td>
      <td>0.9785</td>
      <td>0.9817</td>
      <td>0.9738</td>
      <td>0.0030</td>
    </tr>
  </tbody>
</table>
</details>

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |
| fold_1 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |
| fold_2 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |
| fold_3 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |
| fold_4 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |




#### `matbench_glass`

Probability ROC AUC below is recomputed from the original saved positive-class probabilities. Balanced accuracy, accuracy and F1 use p > 0.5. Predictions are aligned by sample ID with official test labels. Statistics are unweighted five-fold means and population standard deviations (ddof=0).

[Classification score audit and file provenance (JSON)](../static/classification_scores.json)

###### Fold scores

| fold | accuracy | balanced accuracy | f1 | probability ROC AUC |
|------|------|------|------|------|
| fold_0 | 0.8988 | 0.8576 | 0.9306 | 0.9621 |
| fold_1 | 0.8724 | 0.8264 | 0.9124 | 0.9489 |
| fold_2 | 0.8856 | 0.8411 | 0.9216 | 0.9404 |
| fold_3 | 0.8944 | 0.8518 | 0.9276 | 0.9531 |
| fold_4 | 0.8952 | 0.8561 | 0.9279 | 0.9525 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| accuracy | 0.8893 | 0.8988 | 0.8724 | 0.0095 |
| balanced accuracy | 0.8466 | 0.8576 | 0.8264 | 0.0116 |
| f1 | 0.9240 | 0.9306 | 0.9124 | 0.0065 |
| probability ROC AUC | 0.9514 | 0.9621 | 0.9404 | 0.0070 |

<details><summary>Original stored classification scores (historical)</summary>
<p>These values reproduce the original submission artifact. Older stored <code>rocauc</code> values may reflect thresholded decisions, whose AUC equals balanced accuracy; they must not be interpreted as the recomputed probability ROC AUC above.</p>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>fold</th>
      <th>accuracy</th>
      <th>balanced_accuracy</th>
      <th>f1</th>
      <th>stored rocauc (historical)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>fold_0</td>
      <td>0.8988</td>
      <td>0.8576</td>
      <td>0.9306</td>
      <td>0.9621</td>
    </tr>
    <tr>
      <td>fold_1</td>
      <td>0.8724</td>
      <td>0.8264</td>
      <td>0.9124</td>
      <td>0.9489</td>
    </tr>
    <tr>
      <td>fold_2</td>
      <td>0.8856</td>
      <td>0.8411</td>
      <td>0.9216</td>
      <td>0.9404</td>
    </tr>
    <tr>
      <td>fold_3</td>
      <td>0.8944</td>
      <td>0.8518</td>
      <td>0.9276</td>
      <td>0.9531</td>
    </tr>
    <tr>
      <td>fold_4</td>
      <td>0.8952</td>
      <td>0.8561</td>
      <td>0.9279</td>
      <td>0.9525</td>
    </tr>
  </tbody>
</table><table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>metric</th>
      <th>mean</th>
      <th>max</th>
      <th>min</th>
      <th>std</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>accuracy</td>
      <td>0.8893</td>
      <td>0.8988</td>
      <td>0.8724</td>
      <td>0.0095</td>
    </tr>
    <tr>
      <td>balanced_accuracy</td>
      <td>0.8466</td>
      <td>0.8576</td>
      <td>0.8264</td>
      <td>0.0116</td>
    </tr>
    <tr>
      <td>f1</td>
      <td>0.9240</td>
      <td>0.9306</td>
      <td>0.9124</td>
      <td>0.0065</td>
    </tr>
    <tr>
      <td>stored rocauc (historical)</td>
      <td>0.9514</td>
      <td>0.9621</td>
      <td>0.9404</td>
      <td>0.0070</td>
    </tr>
  </tbody>
</table>
</details>

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'key': 'ft-composition260-s...` |
| fold_1 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |
| fold_2 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'key': 'ft-composition260-s...` |
| fold_3 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'key': 'ft-composition260-s...` |
| fold_4 | `{'genuine_gradient_training': True, 'probability_definition': 'P(True)', 'protocol_sha256': '20f31a8549c30edb6cfd00b39e19fd9773e56bb1d4c7f6f61508599db904510f', 'selected': {'baseline_key': 'frozen-com...` |




#### `matbench_jdft2d`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 19.0785 | 44.4494 | 20.6294 | 367.0488 |
| fold_1 | 27.7549 | 67.0729 | 0.2010 | 341.8347 |
| fold_2 | 46.0301 | 145.6959 | 0.5254 | 888.5764 |
| fold_3 | 23.0592 | 50.8069 | 0.1572 | 319.5028 |
| fold_4 | 34.0352 | 154.5484 | 0.4083 | 1568.0982 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 29.9916 | 46.0301 | 19.0785 | 9.4418 |
| rmse | 92.5147 | 154.5484 | 44.4494 | 47.6938 |
| mape* | 4.3843 | 20.6294 | 0.1572 | 8.1237 |
| max_error | 697.0122 | 1568.0982 | 319.5028 | 484.3610 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': 'fe0c7bb3246799c7704ba439a3da77a55d8075e1179aaeccb452f17a706bb63b', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s4-e4-median', 'kind': 'fin...` |
| fold_1 | `{'protocol_sha256': 'fe0c7bb3246799c7704ba439a3da77a55d8075e1179aaeccb452f17a706bb63b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e4-median', 'key': 'ft-all370-s0-e4-...` |
| fold_2 | `{'protocol_sha256': 'fe0c7bb3246799c7704ba439a3da77a55d8075e1179aaeccb452f17a706bb63b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s1-e4-...` |
| fold_3 | `{'protocol_sha256': 'fe0c7bb3246799c7704ba439a3da77a55d8075e1179aaeccb452f17a706bb63b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e4-median', 'key': 'ft-all370-s4-e4-...` |
| fold_4 | `{'protocol_sha256': 'fe0c7bb3246799c7704ba439a3da77a55d8075e1179aaeccb452f17a706bb63b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s1-e4-...` |




#### `matbench_log_gvrh`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.0731 | 0.1122 | 0.0586 | 0.9112 |
| fold_1 | 0.0740 | 0.1158 | 0.0590 | 1.1221 |
| fold_2 | 0.0724 | 0.1133 | 0.0588 | 0.9289 |
| fold_3 | 0.0747 | 0.1160 | 0.0589 | 0.8999 |
| fold_4 | 0.0721 | 0.1129 | 0.0568 | 0.7276 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.0732 | 0.0747 | 0.0721 | 0.0010 |
| rmse | 0.1140 | 0.1160 | 0.1122 | 0.0016 |
| mape* | 0.0584 | 0.0590 | 0.0568 | 0.0008 |
| max_error | 0.9179 | 1.1221 | 0.7276 | 0.1252 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': 'fcb20380bbc67ad1373c408e0fd9ea61cc803a0dd2717030888202542a79711b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e4-...` |
| fold_1 | `{'protocol_sha256': 'fcb20380bbc67ad1373c408e0fd9ea61cc803a0dd2717030888202542a79711b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e4-...` |
| fold_2 | `{'protocol_sha256': 'fcb20380bbc67ad1373c408e0fd9ea61cc803a0dd2717030888202542a79711b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e8-...` |
| fold_3 | `{'protocol_sha256': 'fcb20380bbc67ad1373c408e0fd9ea61cc803a0dd2717030888202542a79711b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e8-...` |
| fold_4 | `{'protocol_sha256': 'fcb20380bbc67ad1373c408e0fd9ea61cc803a0dd2717030888202542a79711b', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e4-...` |




#### `matbench_log_kvrh`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 0.0539 | 0.1058 | 0.0362 | 1.6483 |
| fold_1 | 0.0529 | 0.1080 | 0.0350 | 1.2802 |
| fold_2 | 0.0506 | 0.0982 | 0.0341 | 1.2090 |
| fold_3 | 0.0574 | 0.1143 | 0.0418 | 1.3423 |
| fold_4 | 0.0524 | 0.1022 | 0.0351 | 1.3629 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 0.0535 | 0.0574 | 0.0506 | 0.0022 |
| rmse | 0.1057 | 0.1143 | 0.0982 | 0.0054 |
| mape* | 0.0364 | 0.0418 | 0.0341 | 0.0028 |
| max_error | 1.3685 | 1.6483 | 1.2090 | 0.1498 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': '3d174c5777604f61dc9e4faf8ad13757ac6bfcadf7529193b759c44622bb998a', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s3-e8-...` |
| fold_1 | `{'protocol_sha256': '3d174c5777604f61dc9e4faf8ad13757ac6bfcadf7529193b759c44622bb998a', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s5-e8-...` |
| fold_2 | `{'protocol_sha256': '3d174c5777604f61dc9e4faf8ad13757ac6bfcadf7529193b759c44622bb998a', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e4-...` |
| fold_3 | `{'protocol_sha256': '3d174c5777604f61dc9e4faf8ad13757ac6bfcadf7529193b759c44622bb998a', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s3-e4-...` |
| fold_4 | `{'protocol_sha256': '3d174c5777604f61dc9e4faf8ad13757ac6bfcadf7529193b759c44622bb998a', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s3-e4-...` |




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




#### `matbench_steels`

###### Fold scores

| fold | mae | rmse | mape* | max_error |
|------|------|------|------|------|
| fold_0 | 91.7125 | 145.3805 | 0.0592 | 711.1856 |
| fold_1 | 61.1407 | 84.8194 | 0.0442 | 395.2734 |
| fold_2 | 66.6512 | 94.5204 | 0.0487 | 418.5931 |
| fold_3 | 79.8237 | 102.8314 | 0.0577 | 323.6138 |
| fold_4 | 77.5926 | 126.4329 | 0.0592 | 573.5070 |

###### Fold score stats

| metric | mean | max | min | std |
|--------|------|-----|-----|-----|
| mae | 75.3841 | 91.7125 | 61.1407 | 10.6803 |
| rmse | 110.7969 | 145.3805 | 84.8194 | 22.1075 |
| mape* | 0.0538 | 0.0592 | 0.0442 | 0.0062 |
| max_error | 484.4346 | 711.1856 | 323.6138 | 139.6410 |

###### Fold parameters

| fold | params dict|
|------|------------|
| fold_0 | `{'protocol_sha256': 'cf5e95406b84533d700b95d052b73e0b1d3121dc6faa354bae031b0817668dbe', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-composition260-s4-e4-median', 'kin...` |
| fold_1 | `{'protocol_sha256': 'cf5e95406b84533d700b95d052b73e0b1d3121dc6faa354bae031b0817668dbe', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-all370-s2-e8-...` |
| fold_2 | `{'protocol_sha256': 'cf5e95406b84533d700b95d052b73e0b1d3121dc6faa354bae031b0817668dbe', 'real_gradient_training': True, 'selected': {'baseline_key': 'frozen-all370-e8-median', 'key': 'ft-composition26...` |
| fold_3 | `{'protocol_sha256': 'cf5e95406b84533d700b95d052b73e0b1d3121dc6faa354bae031b0817668dbe', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s1-e8-median', 'kind': 'fin...` |
| fold_4 | `{'protocol_sha256': 'cf5e95406b84533d700b95d052b73e0b1d3121dc6faa354bae031b0817668dbe', 'real_gradient_training': True, 'selected': {'baseline_key': None, 'key': 'ft-all370-s5-e8-median', 'kind': 'fin...` |




