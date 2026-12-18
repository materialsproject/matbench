#!/bin/bash
# One Matbench split, end to end: build data, fine-tune on a Modal B200, predict the test set on a Modal H100.
#   usage: bash run_fold.sh K          (K = 0..4; needs DATA=<Matbench data dir> and TEMPLATE=<Halo gpt-oss-multiturn.jinja>)
# Then: python record.py --pred expt_gap:K=replies/splitK --pred expt_is_metal:K=replies/splitK ... --out results.json.gz
set -e
K=$1; S=split$K
cd "$(dirname "$0")"
python3 build_data.py "$DATA" data/$S --fold $K
cp data/$S/train.jsonl data/$S/train_$S.jsonl
cp "$TEMPLATE" data/gpt-oss-multiturn.jinja
sed -e "s#SPLIT#$S#g" configs/sft_template.yaml > configs/$S.yaml
modal run train_modal.py --method sft --config configs/$S.yaml --name $S \
  --upload "data/$S/train_$S.jsonl data/gpt-oss-multiturn.jinja"
CK=$(modal volume ls buildops-halo /checkpoints/$S | grep -o "checkpoint-[0-9]*" | sort -t- -k2 -n | tail -1)
PROMPTS=data/$S modal run predict_modal.py --specs "$S=/mnt/halo/checkpoints/$S/$CK:mt"
