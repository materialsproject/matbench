# MatSelect-HYD

**Built with PriorLabs-TabPFN**

Model name: TabPFN-MatSelect-HYD. This partial Matbench v0.1 submission covers seven regression and two binary classification tasks, with separate fits on each task and outer training fold. Time constraints prevented completing perovskites, mp_gap, mp_is_metal and mp_e_form. No overall 13-task ranking is claimed.

For regression, three composition-group validation folds within each outer training set select among 1,206 recipes by mean MAE with fixed index ties. For classification, 318 recipes use training-only probability selection. Five final models per task are frozen before held-out inference. The combined file contains 44,156 predictions, including positive-class probabilities for both classifiers.

## Provenance

We retain the exact task records from [#437](https://github.com/materialsproject/matbench/pull/437) and corrected [#435](https://github.com/materialsproject/matbench/pull/435). The unified steel run is distinct from [#407](https://github.com/materialsproject/matbench/pull/407). The additional tasks are log_gvrh, log_kvrh, expt_is_metal and glass.

Early JDFT2D exploration used fold 0 training data that overlapped other folds' test labels. The corrected result of 29.9916 meV/atom replaced 28.7333 irrespective of direction. The corrected full grid was evaluated independently inside each training set. Historical exposure remains relevant. We have not independently audited upstream foundation-model training data.

One glass inner fit ran with PyTorch 2.9.1+cu128 following a platform interruption. Other glass fits used 2.13.0+cu126. We retained the original TabPFN 9.2.0 initialization, training schedule and fold boundaries.
