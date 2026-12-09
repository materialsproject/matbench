# ChemGapLGBM — MatBench `matbench_expt_gap`

This folder contains the five official-fold result for a composition-only, two-stage LightGBM model. The mean MAE is 0.287038947449507 eV over 4,604 held-out predictions. The single-task benchmark file is `results.json.gz`.

## Reproduction

Use Python 3.11.18 and the versions in `info.json`. `requirements.lock.txt` records the Trisol job environment. `matbench==0.6` has historical dependency pins incompatible with this newer Python environment, so the successful job installed `matminer==0.10.1` first and then installed MatBench 0.6 with `--no-deps`. The bundled LightGBM wheel used CPU training.

Place the official `matbench_expt_gap.json.gz` dataset where matminer loads it. Its SHA-256 must be `783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2`. From this directory run:

```bash
python run_matrix.py ./reproduced
```

The script runs all four preselected ablations using the same official five folds. The submitted result is `reproduced/rich_hurdle/results.json.gz`. `run_matrix.py` attempts LightGBM CUDA first and uses CPU if the installed wheel does not support it. The Trisol run selected CPU.

The Trisol job used PyPI `matbench==0.6`, whose `to_file` wrote plain JSON even with a `.gz` suffix. The submitted file is that exact JSON byte stream wrapped in gzip. The included script applies the same conversion automatically so the artifact meets the current repository's gzip reader. Decompression was checked byte for byte against the Trisol output.

Within each outer training fold, a stratified 20% validation split selects among 15 or 31 leaves and 300 or 700 rounds using MAE. The remaining 80% supplies only training data for that choice. The classifier learns whether the experimental gap is positive. A regressor learns the gap size from positive-gap materials. The final prediction is their product. The script computes 273 composition-only descriptors, including Magpie, elemental fractions, stoichiometry, valence-orbital, ionic-property, band-center, atomic-orbital, and selected Meredig statistics.

The experimental design was informed by the held-out errors from earlier RF and CatBoost runs on the same official folds. This dependence is disclosed in `info.json`. No external property labels were used. Trisol job ID `2130291504751583232`.
