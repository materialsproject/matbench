# gpt-oss-20b LoRA kNN-prompt

A LoRA fine-tune of gpt-oss-20b that predicts `matbench_expt_gap` and `matbench_expt_is_metal` from the chemical
formula. See `info.json` for the method, the leakage rules and the disclosures.

## Data

Only Matbench's own public data is used. Put these five files in one folder (`DATA` below):

| File | Source | sha256 (first 12) |
|---|---|---|
| `matbench_expt_gap.json.gz` | https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz | `783e7d1461eb` |
| `matbench_expt_is_metal.json.gz` | https://ml.materialsproject.org/projects/matbench_expt_is_metal.json.gz | `8f2a4f9bacdc` |
| `matbench_glass.json.gz` | https://ml.materialsproject.org/projects/matbench_glass.json.gz | `36beb654e2a4` |
| `matbench_steels.json.gz` | https://ml.materialsproject.org/projects/matbench_steels.json.gz | `473bc4957b2e` |
| `matbench_v0.1_validation.json` | `matbench/matbench_v0.1_validation.json` in this repository (the official splits) | `94c17bc3dac3` |

The four dataset files are the ones matminer downloads (same URLs and hashes as its dataset catalogue).
`build_data.py` turns them into each fold's training rows and test prompts; nothing else goes into training.

## Reproduce one fold

Needs a Modal account (or the scripts adapted to your own GPU) and Halo's chat template. Cost on Modal: about $1.50-2
per fold (about 11 min on one B200 for training, about 3 min on one H100 for prediction), about $9 for all five.
GPU training and vLLM inference are not bit-exact, so a rerun matches within run-to-run noise (two inference runs of
our fold 0 differed by 0.0004 eV MAE).

```bash
export DATA=/path/to/matbench_data        # the five files above
export TEMPLATE=/path/to/halo/jinja-templates/gpt-oss/gpt-oss-multiturn.jinja   # github.com/whitecircle/halo
bash run_fold.sh 1                        # build data, train (Modal B200), predict the test set (Modal H100)
```

After all five folds:

```bash
python record.py $(for k in 0 1 2 3 4; do echo --pred expt_gap:$k=replies/split$k --pred expt_is_metal:$k=replies/split$k; done) \
    --out results.json.gz
```

| File | Role |
|---|---|
| `build_data.py` | training rows and test prompts for one fold, with the leakage checks |
| `configs/sft_template.yaml` | Halo SFT config (LoRA r16, 2 epochs) |
| `train_modal.py` | runs Halo's trainer on a Modal B200 |
| `predict_modal.py` | vLLM on a Modal H100, greedy; keeps first-token log-probs for P(metal) |
| `record.py` | Matbench's own `record` step into `results.json.gz` |
| `run_fold.sh` | the steps above for one fold |
