#!/usr/bin/env bash
# Head-to-head with Rubtsov et al. (imKT), all steps in order, foreground, finished parts skipped on rerun.
# Read RUBTSOV_PLAN.md first.   Total ~2-3 h on an RTX 4060 (text models ~5 min each, students ~2-5 min each).
#
# Needs: the conda env "rubtsov" for the text models (RUBTSOV_PLAN.md step 0) and alignn_train for the rest.
# Usage (from ~/material_discovery_gnn/scripts):
#     bash ../rubtsov/run_rubtsov.sh
#     STEPS="1 2" bash ../rubtsov/run_rubtsov.sh      # only some steps
#     SEEDS="42" bash ../rubtsov/run_rubtsov.sh       # quick, one seed
set -u
BASE=${BASE:-~/material_discovery_gnn}
REPO=${REPO:-~/multimat-modernbert}
SEEDS=${SEEDS:-"42 43 44"}
STEPS=${STEPS:-"0 1 2 3 4"}
OURS=${OURS:-"final_best"}           # our distilled run name prefix (from run_tuning.sh stage 4)
CTRL=${CTRL:-"final_ctrl"}           # our no-teacher control
STUDENT_ARGS=${STUDENT_ARGS:-}    # extra options for our student fine-tuning, e.g. "--epochs 100"
PY_MAIN=${PY_MAIN:-"conda run --no-capture-output -n alignn_train python3 -u"}
PY_TEXT=${PY_TEXT:-"conda run --no-capture-output -n rubtsov python3 -u"}
RB="$(cd "$(dirname "$0")" && pwd)/rubtsov_benchmark.py"
cd "${SCRIPTS:-$(pwd)}"
[ -f step2_align_crabnet_to_alignn.py ] || { echo "run this from the scripts/ folder"; exit 1; }
has () { [[ " $STEPS " == *" $1 "* ]]; }
set -e

if has 0; then
  echo "########## 0. their code + data ##########"
  [ -d "$REPO" ] || git clone https://github.com/korolewadim/multimat-modernbert "$REPO"
  $PY_MAIN "$RB" prepare --repo "$REPO" ${MATBENCH:-}
fi

if has 1; then
  echo "########## 1. reproduce their published SNUMAT-HSE number (gate: about 0.434 eV) ##########"
  for s in $SEEDS; do $PY_TEXT "$RB" text --bench snumat_hse --model korolewadim/multimat-modernbert --seed "$s" --base "$BASE"; done
  for s in $SEEDS; do $PY_TEXT "$RB" text --bench snumat_hse --model m3rg-iitd/matscibert --seed "$s" --base "$BASE"; done
fi

if has 2; then
  echo "########## 2. Way A: their model on OUR Tier-3 and Tier-2 rows ##########"
  for B in ours_t3 ours_t2; do for s in $SEEDS; do
    $PY_TEXT "$RB" text --bench "$B" --model korolewadim/multimat-modernbert --seed "$s" --base "$BASE"
  done; done
fi

if has 3; then
  echo "########## 3. Way B: OUR student on THEIR benchmark(s) ##########"
  for B in snumat_hse matbench_expt_gap; do
    [ "$B" = matbench_expt_gap ] && [ ! -d "$BASE/models/rubtsov/matbench_expt_gap_f0" ] && continue
    for s in $SEEDS; do
      $PY_MAIN "$RB" student --bench "$B" --init stageA --seed "$s" $STUDENT_ARGS
      [ -f "$BASE/models/alignment/${CTRL}_s$s/best.pt" ] && $PY_MAIN "$RB" student --bench "$B" --init "${CTRL}_s$s" --seed "$s" $STUDENT_ARGS
      [ -f "$BASE/models/alignment/${OURS}_s$s/best.pt" ] && $PY_MAIN "$RB" student --bench "$B" --init "${OURS}_s$s" --seed "$s" $STUDENT_ARGS
      [ "$B" = matbench_expt_gap ] && $PY_TEXT "$RB" text --bench "$B" --model korolewadim/multimat-modernbert --seed "$s" --base "$BASE"
    done
  done
fi

if has 4; then
  echo "########## 4. report ##########"
  RUNS=""; for s in $SEEDS; do RUNS="$RUNS ${CTRL}_s$s ${OURS}_s$s"; done
  $PY_MAIN "$RB" report --base "$BASE" --runs $RUNS crabnet_stageA_s42 magpie_gbm_fid_s42
fi
echo "Done $(date '+%F %T')"
