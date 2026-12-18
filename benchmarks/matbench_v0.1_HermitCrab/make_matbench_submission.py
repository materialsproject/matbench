#!/usr/bin/env python3
"""
Builds the Matbench results file from the saved seed predictions.
Only writes one file:
    <out>/matbench_v0.1_<name>/results.json.gz      (default <out> = current folder)
Run from the clean project folder made by hc_clean.py (it reads models/rubtsov/):
    python3 make_matbench_submission.py --name HermitCrab --out <folder>

It downloads the official matbench_expt_gap dataset (needed by matbench to
record and score), checks every fold against the official split and targets,
records the seed-averaged predictions, writes results.json.gz, then re-opens that file and prints the official score.
"""
import argparse, glob, os
import numpy as np, pandas as pd
from matbench.bench import MatbenchBenchmark

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", default="crabnet_final_best")
ap.add_argument("--root", default="models/rubtsov", help="per-fold predictions (relative to the current folder)")
ap.add_argument("--out", default=".", help="folder in which matbench_v0.1_<name>/ is written")
a = ap.parse_args()

mb = MatbenchBenchmark(autoload=False, subset=["matbench_expt_gap"])
task = mb.matbench_expt_gap
task.load()
for fold in task.folds:
    files = sorted(glob.glob(f"{a.root}/matbench_expt_gap_f{fold}/{a.model}_s*/test_predictions.csv"))
    assert files, f"no predictions for fold {fold}"
    official = list(task.validation[task.folds_map[fold]].test)        # official order
    truth = task.df.loc[official, task.metadata.target].values
    preds = []
    for p in files:
        d = pd.read_csv(p)
        d.index = [f"mb-expt-gap-{int(r) + 1:04d}" for r in d["row_id"]]
        assert set(d.index) == set(official) and len(d) == len(official), \
            f"fold {fold}: {p} is not the official test set"
        d = d.loc[official]                                           # reorder to official
        diff = np.abs(d["target"].values - truth).max()
        assert diff < 1e-6, f"fold {fold}: {p} targets differ from official (max {diff})"
        preds.append(d["pred"].values)
    P = np.stack(preds)
    seeds = [p.split("/")[-2].split("_s")[-1] for p in files]
    task.record(fold, P.mean(0), std=P.std(0),
                params={"n_seeds": len(files), "seeds": ",".join(seeds),
                        "ensemble": "mean of seed predictions"})
    print(f"fold {fold}: {P.shape[1]} predictions, {len(files)} seeds, "
          f"split + targets match official")

d = os.path.join(os.path.expanduser(a.out), f"matbench_v0.1_{a.name}")
os.makedirs(d, exist_ok=True)
path = os.path.join(d, "results.json.gz")
if os.path.exists(path):
    print("note: replacing existing", path)
tmp = path[:-3]                                   # plain results.json, scored then compressed
mb.to_file(tmp)
mb2 = MatbenchBenchmark.from_file(tmp)
mb2.matbench_expt_gap.load()
sc = mb2.matbench_expt_gap.scores
print("official scorer MAE: mean %.4f  std %.4f" % (sc["mae"]["mean"], sc["mae"]["std"]))
print("all folds recorded:", mb2.is_recorded, "| valid:", mb2.is_valid)

# matbench 0.6 (PyPI) writes plain JSON even for a .gz name; the leaderboard
# repository expects a real gzip file, so compress it explicitly.
import gzip, shutil
with open(tmp, "rb") as fi, gzip.open(path, "wb") as fo:
    shutil.copyfileobj(fi, fo)
os.remove(tmp)
print("wrote", path, "(gzip)")
