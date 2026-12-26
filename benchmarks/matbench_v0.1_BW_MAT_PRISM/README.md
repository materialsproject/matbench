# BW-MAT-PRISM (Matbench v0.1 Composition-Only Submission)

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)
**Verification Repository:** https://github.com/c1theo/BW-MAT-PRISM

## Summary of Official 5-Fold Results

| Task | Type | Metric | BW-MAT-PRISM (5-Fold Mean +/- SD) |
| :--- | :--- | :--- | :---: |
| `matbench_steels` | regression | MAE (MPa) | 77.7617 +/- 8.5346 |
| `matbench_expt_gap` | regression | MAE (eV) | 0.3100 +/- 0.0219 |
| `matbench_expt_is_metal` | classification | ROC-AUC (prob.) | 0.9796 +/- 0.0020 (BA 0.9284) |
| `matbench_glass` | classification | ROC-AUC (prob.) | 0.9575 +/- 0.0075 (BA 0.8662) |

## Reproduction

```bash
pip install -r requirements.txt
python run_bw_mat_prism.py
```

All predictions are recorded directly via the unmodified `matbench.MatbenchBenchmark` API (`mb.to_file("results/results.json.gz")`), with continuous probabilities `P(target=True)` in `[0, 1]` exported for both classification tasks.
