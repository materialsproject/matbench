# gpt-oss-20b LoRA kNN-prompt

A LoRA fine-tune of gpt-oss-20b that predicts `matbench_expt_gap` and `matbench_expt_is_metal` from the chemical
formula. See `info.json` for the method, the leakage rules and the disclosures.

## Reproduce one fold

Needs a Modal account, Matbench's data files and Halo's chat template.

```bash
export DATA=/path/to/matbench_data        # matbench_{expt_gap,expt_is_metal,glass,steels}.json.gz + matbench_v0.1_validation.json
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
