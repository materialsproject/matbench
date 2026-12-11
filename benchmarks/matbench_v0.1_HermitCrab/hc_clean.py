#!/usr/bin/env python3
"""
hc_clean.py -- leakage-free HermitCrab retrain for Matbench matbench_expt_gap
============================================================================

Builds a SEPARATE project folder in which every matbench_expt_gap composition (all 4,604) is removed
from the teacher data, the student data and (if present) the teacher's graph cache. The source
project folder is only READ, never written.

  prepare   1. reads the 4,604 Matbench compositions
            2. removes every row whose composition matches one of them from
               teacher_{train,val,test}.csv and student_{train,val,test}.csv
               (match = pymatgen reduced formula OR rounded fractional composition, checked on both
               composition_group_id and the formula column -- deliberately over-inclusive).
               The train/val/test assignment of the remaining compositions is unchanged.
            3. graph cache: if the source has data/alignn_fidelity_graphs, the existing shards are
               reused (symlinked, index.csv filtered); otherwise run_clean.sh builds the cache
               from the filtered teacher CSVs.
            4. copies the training scripts into <dst>/scripts; in the stage-A script it sets the
               settings of the original stage-A run (batch 1024, 400 epochs, patience 100) and
               disables the laptop thermal pause, nothing else
            5. writes <dst>/scripts/run_clean.sh with the exact recipe of the submitted run (RECIPE)
  summary   Matbench fold MAEs of the clean models (ensemble + single seed)

Source folder = a clone of https://github.com/vineettiwari-cmd/HermitCrab (commit 47a45b5) with the
data placed by its setup_data.py (Zenodo 10.5281/zenodo.24919779), or the original project folder.

Usage (conda env from the repository's environment.yml, plus matminer):
    python3 hc_clean.py prepare --src <HermitCrab clone> --dst <new folder> --rubtsov <this folder>/rubtsov_benchmark.py --dry_run
    python3 hc_clean.py prepare --src <HermitCrab clone> --dst <new folder> --rubtsov <this folder>/rubtsov_benchmark.py
    bash <new folder>/scripts/run_clean.sh
    python3 hc_clean.py summary --dst <new folder>
"""
import os
import re
import sys
import glob
import json
import shlex
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
STUDENT_SCRIPTS = ["train_crabnet_student_final.py", "step2_align_crabnet_to_alignn.py",
                   "train_alignn_teacher_fidelity.py"]
OPTIONAL_SCRIPTS = ["compare_runs.py", "summarize_tuning.py"]
N_MATBENCH = 4604


def log(m=""):
    print(m, flush=True)


def read_csv_str(path, **kw):
    """Everything as text: keeps the composition 'NaN' (sodium nitride) and every number unchanged."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, low_memory=False, **kw)


# =============================================================================
# composition keys
# =============================================================================
_KEY_CACHE = {}


def comp_keys(s):
    """Two canonical keys of a formula: pymatgen reduced formula and rounded fractional composition."""
    s = str(s).strip()
    if s in _KEY_CACHE:
        return _KEY_CACHE[s]
    keys = ()
    if s and s.lower() not in ("none",):
        try:
            from pymatgen.core import Composition
            c = Composition(s)
            if c.num_atoms > 0:
                frac = c.fractional_composition.as_dict()
                fk = "|".join(f"{el}:{round(v, 4):.4f}" for el, v in sorted(frac.items()) if v > 0)
                keys = ("R:" + c.reduced_formula, "F:" + fk)
        except Exception:
            keys = ()
    _KEY_CACHE[s] = keys
    return keys


def matches(series, mb_keys):
    u = pd.unique(series)
    hit = {v: any(k in mb_keys for k in comp_keys(v)) for v in u}
    return series.map(hit).astype(bool)


# =============================================================================
# Matbench compositions
# =============================================================================
def load_matbench(src, mb_csv):
    if mb_csv:
        df = pd.read_csv(mb_csv, keep_default_na=False)
        col = "composition" if "composition" in df else "formula"
        f, origin = df[col].astype(str), mb_csv
    else:
        f, origin = None, None
        try:
            from matminer.datasets import load_dataset
            f, origin = load_dataset("matbench_expt_gap")["composition"].astype(str), "matminer"
        except Exception as e:  # noqa: BLE001
            log(f"[matbench] matminer not usable here ({type(e).__name__}); using the fold files of the "
                f"earlier Matbench run instead")
            parts = []
            for p in sorted(glob.glob(os.path.join(src, "models", "rubtsov", "matbench_expt_gap_f0", "data", "*.csv"))):
                parts.append(pd.read_csv(p, usecols=["row_id", "formula"], keep_default_na=False))
            if not parts:
                sys.exit("No Matbench data: install matminer, or pass --mb_csv <csv with a composition column>")
            d = pd.concat(parts).drop_duplicates("row_id")
            f, origin = d["formula"].astype(str), "models/rubtsov/matbench_expt_gap_f0/data (train+val+test)"
    f = f.str.strip()
    keys, bad = set(), []
    for s in f.unique():
        k = comp_keys(s)
        if not k:
            bad.append(s)
        keys.update(k)
    log(f"[matbench] {len(f):,} rows, {f.nunique():,} distinct compositions from {origin}")
    if len(f) != N_MATBENCH:
        log(f"[matbench] WARNING: expected {N_MATBENCH:,} rows")
    if bad:
        sys.exit(f"[matbench] {len(bad)} formulas could not be parsed, e.g. {bad[:5]} -- stopping")
    return f, keys


# =============================================================================
# prepare
# =============================================================================
def find_csv(src, prefix, split):
    for c in (os.path.join(src, "data", "splits", prefix, f"{prefix}_{split}.csv"),
              os.path.join(src, "data", "splits", f"{prefix}_{split}.csv")):
        if os.path.exists(c):
            return c
    sys.exit(f"cannot find {prefix}_{split}.csv under {src}/data/splits")


def file_signature(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def formula_col(prefix, cols):
    for c in (["formula_norm", "formula"] if prefix == "student" else ["formula", "formula_norm"]):
        if c in cols:
            return c
    return None


def scan_ids(path, prefix, mb_keys, chunk):
    """Pass 1: composition_group_ids whose id or formula matches Matbench."""
    cols = read_csv_str(path, nrows=0).columns
    fc = formula_col(prefix, cols)
    use = ["composition_group_id"] + ([fc] if fc else [])
    ids, n, hits = set(), 0, set()
    for ch in read_csv_str(path, usecols=use, chunksize=chunk):
        n += len(ch)
        for c in use:
            mc = matches(ch[c], mb_keys)
            hits.update(ch.loc[mc, c].str.strip())
            ids.update(ch.loc[mc, "composition_group_id"].str.strip())
    scan_ids.hits |= hits
    return ids, n, fc


scan_ids.hits = set()


def filter_csv(path, out, prefix, mb_keys, drop_ids, chunk, dry):
    cols = read_csv_str(path, nrows=0).columns
    fc = formula_col(prefix, cols)
    kept = removed = 0
    kept_ids, removed_ids = set(), set()
    first = True
    for ch in read_csv_str(path, chunksize=chunk):
        cid = ch["composition_group_id"].str.strip()
        m = cid.isin(drop_ids) | matches(ch["composition_group_id"], mb_keys)
        if fc:
            m |= matches(ch[fc], mb_keys)
        removed += int(m.sum())
        kept += int((~m).sum())
        removed_ids.update(cid[m])
        kept_ids.update(cid[~m])
        if not dry:
            ch.loc[~m].to_csv(out, index=False, mode="w" if first else "a", header=first)
        first = False
    return {"rows_in": kept + removed, "rows_removed": removed, "rows_kept": kept,
            "compositions_removed": len(removed_ids), "compositions_kept": len(kept_ids)}


def link_cache(src, dst, split, drop_ids, mb_keys, dry):
    s_dir = os.path.join(src, "data", "alignn_fidelity_graphs", split)
    d_dir = os.path.join(dst, "data", "alignn_fidelity_graphs", split)
    idx_p = os.path.join(s_dir, "index.csv")
    if not os.path.exists(idx_p):
        return None                                   # no cache in the source: run_clean.sh builds it
    idx = read_csv_str(idx_p)
    cid = idx["composition_group_id"].str.strip()
    m = cid.isin(drop_ids) | matches(idx["composition_group_id"], mb_keys)
    shards = sorted(glob.glob(os.path.join(s_dir, "graphs_*.bin")))
    used = set(idx["shard"].astype(int))
    names = {f"graphs_{s:05d}.bin" for s in used}
    have = {os.path.basename(p) for p in shards}
    if names - have:
        sys.exit(f"[cache:{split}] index.csv refers to missing shards: {sorted(names - have)[:5]}")
    res = {"graphs_in": len(idx), "graphs_removed": int(m.sum()), "graphs_kept": int((~m).sum()),
           "compositions_removed": int(cid[m].nunique()), "shards_linked": len(shards)}
    if dry:
        return res
    os.makedirs(d_dir, exist_ok=True)
    for p in shards:
        q = os.path.join(d_dir, os.path.basename(p))
        if os.path.lexists(q):
            os.remove(q)
        os.symlink(os.path.realpath(p), q)
    idx.loc[~m].to_csv(os.path.join(d_dir, "index.csv"), index=False)
    info_p = os.path.join(s_dir, "cache_info.json")
    info = json.load(open(info_p)) if os.path.exists(info_p) else {}
    info["csv"] = file_signature(os.path.join(dst, "data", "splits", f"teacher_{split}.csv"))
    info["n_ok"] = int((~m).sum())
    info["matbench_filter"] = {"source_cache": os.path.realpath(s_dir), "graphs_removed": int(m.sum()),
                               "note": "graphs_*.bin are symlinks to the original shards; index.csv lists "
                                       "only the kept graphs ('row' = row number in the ORIGINAL teacher CSV)",
                               "time": datetime.now().isoformat()}
    json.dump(info, open(os.path.join(d_dir, "cache_info.json"), "w"), indent=2)
    return res


def patch_scripts(src, dst, dry):
    sdir, ddir = os.path.join(src, "scripts"), os.path.join(dst, "scripts")
    real_src = os.path.realpath(src)
    home = os.path.expanduser("~")
    variants = sorted({real_src, os.path.abspath(src)}, key=len, reverse=True)
    tilde = [v.replace(home, "~", 1) for v in variants if v.startswith(home)]
    pat = re.compile("(" + "|".join(re.escape(v) for v in variants + tilde) + r")(?=[\"'/])")
    report = {}
    for name in STUDENT_SCRIPTS + OPTIONAL_SCRIPTS:
        p = os.path.join(sdir, name)
        if not os.path.exists(p):
            if name in STUDENT_SCRIPTS:
                sys.exit(f"missing {p}")
            continue
        text = open(p).read()
        changed = []
        out_lines = []
        for i, line in enumerate(text.splitlines(keepends=True), 1):
            new = pat.sub(dst, line)
            if new != line:
                changed.append((i, line.rstrip(), new.rstrip()))
            out_lines.append(new)
        new_text = "".join(out_lines)
        if name == "train_crabnet_student_final.py":
            for key, val in STAGE_A_SETTINGS.items():
                rx = re.compile(rf"^{key} = .*$", re.M)
                m = rx.search(new_text)
                if not m:
                    sys.exit(f"{name}: no line '{key} = ...'")
                ln = new_text[:m.start()].count("\n") + 1
                if m.group(0) != f"{key} = {val}":
                    changed.append((ln, m.group(0), f"{key} = {val}"))
                    new_text = new_text[:m.start()] + f"{key} = {val}" + new_text[m.end():]
        left = [l for l in new_text.splitlines() if pat.search(l)]
        if left:
            sys.exit(f"{name}: still refers to the original folder after patching: {left[:3]}")
        report[name] = changed
        if not dry:
            os.makedirs(ddir, exist_ok=True)
            open(os.path.join(ddir, name), "w").write(new_text)
    return report


# ---------------------------------------------------------------------------
# run plan from the ORIGINAL runs' saved configurations
# ---------------------------------------------------------------------------
# The exact recipe of the submitted run. Stage A uses the settings of the ORIGINAL stage-A run
# (crabnet_stageA_config.json of that run: batch 1024, 400 epochs, patience 100; the repository's
# script defaults are 256/120/15). The thermal thresholds only pause/stop training on a hot laptop
# and do not change the result; they are disabled.
STAGE_A_SETTINGS = {"BATCH_SIZE": "1024", "NUM_EPOCHS": "400", "PATIENCE": "100",
                    "TEMP_PAUSE_THRESHOLD_C": "1000.0", "MAX_SAFE_TEMP_HARD_STOP_C": "1000.0"}
# Teacher: the original fidelity teacher was warm-started from an earlier teacher trained on the
# uncleaned data, so the clean teacher trains from scratch. Its training was stopped after epoch
# TEACHER_EPOCHS (best validation epoch 30); --epochs TEACHER_EPOCHS reproduces that run.
TEACHER_EPOCHS = 46
TEACHER_ARGS = ["--seed", "42", "--alignn_layers", "4", "--gcn_layers", "4", "--hidden_features", "256",
                "--head_mode", "delta", "--tier_weights", "1.0", "2.0", "4.0", "--aux_weight", "0.3",
                "--struct_aux", "crystal_system", "log_volume_per_atom", "density", "mean_coordination",
                "--energy_aux", "auto", "--epochs", str(TEACHER_EPOCHS), "--patience", "25", "--lr_patience", "8",
                "--batch_size", "32", "--eval_batch_size", "32", "--lr", "0.0002", "--weight_decay", "1e-05",
                "--grad_clip", "5.0", "--huber_beta", "1.0", "--pool_shards", "6", "--unlabelled_frac", "0.25",
                "--polymorph_mode", "mean", "--log_every", "500"]
# Distillation (latent 1.0 + contrastive 0.5, no prediction loss) and the no-teacher control,
# exactly as in the original final runs (run_tuning.sh stage 4, chosen on our validation split).
STEP2_COMMON = ["--select_on", "guarded", "--guard_weight", "2.0", "--epochs", "60", "--batch_size", "512"]
STEP2_RUNS = {"final_ctrl": ["--ablation", "label"],
              "final_best": ["--ablation", "full", "--lam_pred", "0.0", "--lam_latent", "1.0",
                             "--lam_contrast", "0.5", "--warmup_epochs", "3"]}
TEACHER_TAG = "_alignnfid"


def write_run_plan(src, dst, rb, seeds, dry):
    if not os.path.exists(rb):
        sys.exit(f"missing {rb} (pass --rubtsov <path to rubtsov_benchmark.py>)")
    t_args = TEACHER_ARGS
    runs = [(f"{n}_s{s}", STEP2_RUNS[n] + STEP2_COMMON + ["--seed", str(s)]) for s in seeds for n in STEP2_RUNS]
    q = shlex.quote
    T = " ".join(q(x) for x in t_args)
    L = ["#!/usr/bin/env bash",
         "# Clean (Matbench-leakage-free) HermitCrab retrain. Generated by hc_clean.py "
         + datetime.now().strftime("%Y-%m-%d %H:%M") + ".",
         "# Every step is skipped when its output exists, so after an interruption just run it again.",
         "set -u",
         f"CLEAN={q(dst)}",
         f"RB={q(os.path.abspath(rb))}",
         'cd "$CLEAN/scripts"',
         'LOGS="$CLEAN/logs"; mkdir -p "$LOGS"',
         'INHIBIT=""; systemd-inhibit --what=idle --why=check true >/dev/null 2>&1 && '
         'INHIBIT="systemd-inhibit --what=sleep:idle:handle-lid-switch --why=hermitcrab-clean"',
         'python3 -c "import torch, dgl" 2>/dev/null || { echo "activate the training environment first"; exit 1; }',
         'STEPS=${STEPS:-"1 2 3 4 5"}',
         'has () { [[ " $STEPS " == *" $1 "* ]]; }',
         'fail () { echo "!!! $1 failed -- last lines of $2:"; tail -20 "$2"; exit 1; }',
         "",
         "if has 1; then",
         '  echo "########## 1. fidelity teacher $(date \'+%F %T\') ##########"',
         '  if [ ! -f "$CLEAN/data/alignn_fidelity_graphs/test/index.csv" ]; then',
         f'    python3 -u train_alignn_teacher_fidelity.py --base_dir "$CLEAN" --stage cache {T} 2>&1 | tee "$LOGS/teacher_cache.log"',
         '    [ -f "$CLEAN/data/alignn_fidelity_graphs/test/index.csv" ] || fail cache "$LOGS/teacher_cache.log"',
         "  fi",
         '  if [ ! -f "$CLEAN/models/alignn_teacher_fidelity/metrics.json" ]; then',
         f'    $INHIBIT python3 -u train_alignn_teacher_fidelity.py --base_dir "$CLEAN" --stage train --resume {T} 2>&1 | tee -a "$LOGS/teacher_train.log"',
         '    [ -f "$CLEAN/models/alignn_teacher_fidelity/metrics.json" ] || fail teacher "$LOGS/teacher_train.log"',
         "  else echo '>>> skip teacher training (done)'; fi",
         '  if [ ! -f "$CLEAN/models/alignment/teacher_embeddings_alignn_fidelity/teacher_embeddings_test.pt" ]; then',
         f'    python3 -u train_alignn_teacher_fidelity.py --base_dir "$CLEAN" --stage export {T} 2>&1 | tee "$LOGS/teacher_export.log"',
         '    [ -f "$CLEAN/models/alignment/teacher_embeddings_alignn_fidelity/teacher_embeddings_test.pt" ] '
         '|| fail export "$LOGS/teacher_export.log"',
         "  else echo '>>> skip teacher export (done)'; fi",
         "fi",
         "",
         "if has 2; then",
         '  echo "########## 2. stage A student $(date \'+%F %T\') ##########"',
         '  if [ ! -f "$CLEAN/models/crabnet_student/crabnet_stageA_results.json" ]; then',
         '    $INHIBIT python3 -u train_crabnet_student_final.py 2>&1 | tee "$LOGS/stageA.log"',
         '    [ -f "$CLEAN/models/crabnet_student/crabnet_stageA_results.json" ] || fail stageA "$LOGS/stageA.log"',
         "  else echo '>>> skip stage A (done)'; fi",
         "fi",
         "",
         "if has 3; then",
         '  echo "########## 3. distillation (final_best) + control (final_ctrl), 3 seeds ##########"',
         '  export TEACHER_EMB_DIR="$CLEAN/models/alignment/teacher_embeddings_alignn_fidelity"',
         f"  export TEACHER_TAG={q(TEACHER_TAG)}"]
    for name, a in runs:
        L += [f'  if [ ! -f "$CLEAN/models/alignment/{name}/results.json" ]; then',
              f'    echo "=== {name}  $(date \'+%F %T\')"',
              "    $INHIBIT python3 -u step2_align_crabnet_to_alignn.py " + " ".join(q(x) for x in a)
              + f' --run_name {name} 2>&1 | tee "$LOGS/{name}.log" | grep --line-buffered -E '
              + "'SELF-CHECK|^EPOCH|NEW BEST|EARLY|^TEST TIER|Traceback|Error'",
              f'    [ -f "$CLEAN/models/alignment/{name}/results.json" ] || fail {name} "$LOGS/{name}.log"',
              f"  else echo '>>> skip {name} (done)'; fi"]
    L += ["fi", "",
          "if has 4; then",
          '  echo "########## 4. Matbench expt_gap: official 5 folds, fine-tune each model ##########"',
          '  if [ ! -d "$CLEAN/models/rubtsov/matbench_expt_gap_f4/data" ]; then',
          '    python3 -u "$RB" prepare --ours 2>&1 | tee "$LOGS/matbench_prepare.log"',
          '    [ -d "$CLEAN/models/rubtsov/matbench_expt_gap_f4/data" ] || fail prepare "$LOGS/matbench_prepare.log"',
          "  fi",
          f"  for s in {' '.join(str(s) for s in seeds)}; do",
          "    for init in final_ctrl final_best; do",
          '      python3 -u "$RB" student --bench matbench_expt_gap --init "${init}_s$s" --seed "$s" '
          '2>&1 | tee -a "$LOGS/matbench_${init}.log" | grep --line-buffered -E "TEST MAE|done already|Traceback|Error"',
          "    done",
          "  done",
          "fi",
          "",
          "if has 5; then",
          '  echo "########## 5. summary ##########"',
          f'  python3 {q(os.path.abspath(__file__))} summary --dst "$CLEAN"',
          "fi",
          "echo \"Done $(date '+%F %T')\""]
    path = os.path.join(dst, "scripts", "run_clean.sh")
    if not dry:
        open(path, "w").write("\n".join(L) + "\n")
        os.chmod(path, 0o755)
    return path, t_args, runs


def cmd_prepare(a):
    src, dst = os.path.abspath(os.path.expanduser(a.src)), os.path.abspath(os.path.expanduser(a.dst))
    if os.path.realpath(src) == os.path.realpath(dst) or os.path.realpath(dst).startswith(os.path.realpath(src) + os.sep):
        sys.exit("--dst must be a separate folder, not inside --src")
    if os.path.exists(os.path.join(dst, "data")) and not a.force and not a.dry_run:
        sys.exit(f"{dst} already has data/ -- pass --force to rebuild it (models/ and logs/ are left alone)")
    log(f"source (read only): {src}\nclean folder       : {dst}{'   [DRY RUN: nothing is written]' if a.dry_run else ''}")
    mb, mb_keys = load_matbench(src, a.mb_csv)

    # pass 1: which composition ids match
    log("\n[scan] finding Matbench compositions in teacher and student splits ...")
    drop_ids, files = set(), {}
    for prefix in ("teacher", "student"):
        for sp in SPLITS:
            p = find_csv(src, prefix, sp)
            ids, n, fc = scan_ids(p, prefix, mb_keys, a.chunk)
            files[(prefix, sp)] = p
            drop_ids |= ids
            log(f"   {prefix}_{sp}: {n:,} rows, {len(ids):,} matching compositions (formula column: {fc})")
    log(f"[scan] composition ids to remove (union): {len(drop_ids):,}")

    # pass 2: filtered copies
    log("\n[filter] writing filtered splits ...")
    rep = {"time": datetime.now().isoformat(), "src": src, "dst": dst,
           "matbench_rows": int(len(mb)), "matbench_distinct": int(mb.nunique()),
           "composition_ids_removed": len(drop_ids), "files": {}, "graph_cache": {}}
    if not a.dry_run:
        os.makedirs(os.path.join(dst, "data", "splits"), exist_ok=True)
    for (prefix, sp), p in files.items():
        out = os.path.join(dst, "data", "splits", f"{prefix}_{sp}.csv")
        r = filter_csv(p, out, prefix, mb_keys, drop_ids, a.chunk, a.dry_run)
        rep["files"][f"{prefix}_{sp}"] = r
        log(f"   {prefix}_{sp}: {r['rows_in']:,} -> {r['rows_kept']:,} rows "
            f"(-{r['rows_removed']:,}; -{r['compositions_removed']:,} compositions)")
    gs = os.path.join(src, "data", "splits", "GLOBAL_COMPOSITION_SPLITS.csv")
    if os.path.exists(gs):
        g = read_csv_str(gs)
        m = g["composition_group_id"].str.strip().isin(drop_ids) | matches(g["composition_group_id"], mb_keys)
        if not a.dry_run:
            g.loc[~m].to_csv(os.path.join(dst, "data", "splits", "GLOBAL_COMPOSITION_SPLITS.csv"), index=False)
        log(f"   GLOBAL_COMPOSITION_SPLITS: -{int(m.sum()):,} compositions (split labels of the rest unchanged)")

    # graph cache
    log("\n[cache] reusing the existing graph shards ...")
    for sp in SPLITS:
        r = link_cache(src, dst, sp, drop_ids, mb_keys, a.dry_run)
        rep["graph_cache"][sp] = r
        if r is None:
            log(f"   {sp}: no graph cache in the source -> run_clean.sh builds it from the filtered teacher CSV")
            continue
        log(f"   {sp}: {r['graphs_in']:,} -> {r['graphs_kept']:,} graphs (-{r['graphs_removed']:,}) | "
            f"{r['shards_linked']} shards {'would be ' if a.dry_run else ''}linked, 0 rebuilt")

    # how much of Matbench was in our data at all (any split, teacher or student)
    found = set()
    for h in scan_ids.hits:
        found.update(comp_keys(h))
    mb_in = sum(1 for s in mb.unique() if any(k in found for k in comp_keys(s)))
    rep["matbench_compositions_found_in_our_data"] = mb_in
    log(f"\n[matbench] {mb_in:,} of {mb.nunique():,} Matbench compositions occur somewhere in our teacher or "
        f"student data (any split); all their rows are removed")

    # verification on the written files
    if not a.dry_run:
        log("\n[verify] re-reading the clean files ...")
        bad = 0
        for prefix in ("teacher", "student"):
            for sp in SPLITS:
                p = os.path.join(dst, "data", "splits", f"{prefix}_{sp}.csv")
                ids, n, _ = scan_ids(p, prefix, mb_keys, a.chunk)
                bad += len(ids)
                log(f"   {prefix}_{sp}: {n:,} rows, Matbench compositions left: {len(ids)}")
        have_cache = all(rep["graph_cache"][sp] is not None for sp in SPLITS)
        for sp in (SPLITS if have_cache else ()):
            idx = read_csv_str(os.path.join(dst, "data", "alignn_fidelity_graphs", sp, "index.csv"))
            left = int(matches(idx["composition_group_id"], mb_keys).sum() +
                       idx["composition_group_id"].str.strip().isin(drop_ids).sum())
            bad += left
            log(f"   graph index {sp}: {len(idx):,} graphs, Matbench compositions left: {left}")
        sets = {sp: set(read_csv_str(os.path.join(dst, "data", "splits", f"student_{sp}.csv"),
                                     usecols=["composition_group_id"])["composition_group_id"]) for sp in SPLITS}
        tsets = {sp: set(read_csv_str(os.path.join(dst, "data", "alignn_fidelity_graphs", sp, "index.csv"),
                                      usecols=["composition_group_id"])["composition_group_id"])
                 if have_cache else set() for sp in SPLITS}
        cross = sum(len(x[a_] & y[b_]) for x in (sets, tsets) for y in (sets, tsets)
                    for a_ in SPLITS for b_ in SPLITS if a_ != b_)
        log(f"   split overlap (train/val/test, teacher and student): {cross}")
        if bad or cross:
            sys.exit("[verify] FAILED -- do not train on this folder")
        log("[verify] PASS: no Matbench composition left; splits still composition-disjoint")
        rep["verify"] = "PASS"

    # scripts + run plan
    log("\n[scripts] copying scripts (only the project path changes):")
    pr = patch_scripts(src, dst, a.dry_run)
    for name, ch in pr.items():
        log(f"   {name}: {len(ch)} line(s) changed")
        for i, old, new in ch:
            log(f"      line {i}:\n        - {old.strip()}\n        + {new.strip()}")
    rb = os.path.expanduser(a.rubtsov) if a.rubtsov else os.path.join(src, "rubtsov", "rubtsov_benchmark.py")
    path, t_args, runs = write_run_plan(src, dst, rb, a.seeds, a.dry_run)
    log("\n[plan] teacher: " + " ".join(t_args))
    for name, args_ in runs:
        log(f"[plan] {name}: {' '.join(args_)}")
    rep["teacher_args"], rep["step2_runs"] = t_args, {n: x for n, x in runs}
    rep["stage_a_settings"] = STAGE_A_SETTINGS
    if not a.dry_run:
        json.dump(rep, open(os.path.join(dst, "LEAKAGE_FILTER_REPORT.json"), "w"), indent=2)
        pd.Series(sorted(drop_ids), name="composition_group_id").to_csv(
            os.path.join(dst, "removed_composition_ids.csv"), index=False)
        log(f"\nwritten: {path}\n         {dst}/LEAKAGE_FILTER_REPORT.json\n         {dst}/removed_composition_ids.csv")
        log(f"\nNext:  conda activate alignn_train && bash {path}")
    else:
        log("\n[dry run] nothing written. Run again without --dry_run to build the folder.")


# =============================================================================
# summary
# =============================================================================
def fold_scores(root, model):
    rows = []
    for k in range(5):
        fs = sorted(glob.glob(os.path.join(root, f"matbench_expt_gap_f{k}", f"crabnet_{model}_s*", "test_predictions.csv")))
        if not fs:
            return None
        dfs = [pd.read_csv(f) for f in fs]
        base = dfs[0][["row_id", "target"] + [c for c in ("in_our_train", "in_our_val", "leak_free") if c in dfs[0]]]
        P = np.stack([d.set_index("row_id").loc[base["row_id"], "pred"].values for d in dfs])
        y = base["target"].values
        rows.append({"fold": k, "n_seeds": len(fs), "ens_mae": float(np.mean(np.abs(P.mean(0) - y))),
                     "single_mae": float(np.mean([np.mean(np.abs(p - y)) for p in P])),
                     "in_our_data": float(base.get("in_our_train", pd.Series([False])).astype(str).str.lower()
                                          .eq("true").mean())})
    return pd.DataFrame(rows)


def cmd_summary(a):
    src, dst = (os.path.expanduser(a.src) if a.src else None), os.path.expanduser(a.dst)
    log(f"{'model':<34}{'ensemble MAE':>14}{'fold sd':>9}{'single-seed':>13}{'test rows in our train':>24}")
    for label, root in ((("OLD (leaky)", src),) if src else ()) + (("CLEAN", dst),):
        for model in ("final_best", "final_ctrl"):
            d = fold_scores(os.path.join(root, "models", "rubtsov"), model)
            name = f"{label} {'HermitCrab' if model == 'final_best' else 'control'}"
            if d is None:
                log(f"{name:<34}{'(not run)':>14}")
                continue
            log(f"{name:<34}{d.ens_mae.mean():>14.4f}{d.ens_mae.std(ddof=1):>9.4f}{d.single_mae.mean():>13.4f}"
                f"{d.in_our_data.mean():>23.1%}")
    log("\nThe CLEAN rows must show 0.0% in the last column (the benchmark recomputes it from the clean splits).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", required=True, help="source project folder (read only)")
    p.add_argument("--dst", required=True, help="new clean project folder")
    p.add_argument("--rubtsov", default=None,
                   help="rubtsov_benchmark.py to use (default: <src>/rubtsov/rubtsov_benchmark.py)")
    p.add_argument("--mb_csv", default=None, help="optional CSV with the Matbench compositions")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--chunk", type=int, default=50000)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--force", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--src", default=None, help="optional: the original (leaky) project, for comparison")
    s.add_argument("--dst", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
