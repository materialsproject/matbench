"""Step 1: matbench_jdft2d classic baseline (matminer features + tree models), official 5-fold protocol."""
import os, sys, time, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "3")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from matbench.bench import MatbenchBenchmark
from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
from matminer.featurizers.conversions import StructureToComposition
from sklearn.ensemble import ExtraTreesRegressor
import lightgbm as lgb

TASK = sys.argv[1] if len(sys.argv) > 1 else "matbench_jdft2d"
OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
mb = MatbenchBenchmark(autoload=False, subset=[TASK])
task = list(mb.tasks)[0]; task.load()
df = task.df.copy()
print("loaded", len(df), "rows", round(time.time()-t0, 1), "s", flush=True)

def featurize(structs):
    d = pd.DataFrame({"structure": structs.values}, index=structs.index)
    c = StructureToComposition(); c.set_n_jobs(1); d = c.featurize_dataframe(d, "structure", pbar=False)
    for f in [ElementProperty.from_preset("magpie"), Stoichiometry(), ValenceOrbital()]:
        f.set_n_jobs(1); d = f.featurize_dataframe(d, "composition", pbar=False, ignore_errors=True)
    for f in [DensityFeatures(), GlobalSymmetryFeatures(["spacegroup_num", "crystal_system_int", "is_centrosymmetric", "n_symmetry_ops"])]:
        f.set_n_jobs(1); d = f.featurize_dataframe(d, "structure", pbar=False, ignore_errors=True)
    X = d.drop(columns=["structure", "composition"]).apply(pd.to_numeric, errors="coerce").astype(float)
    return X.fillna(X.median())

X_all = featurize(df["structure"])
cache = os.path.join(OUT, f"{TASK}_matminer.parquet"); X_all.to_parquet(cache)
print("features", X_all.shape, round(time.time()-t0, 1), "s", flush=True)

res = {"et": [], "lgb": [], "avg": []}
for fold in task.folds:
    tr_in, tr_out = task.get_train_and_val_data(fold)
    te_in, te_out = task.get_test_data(fold, include_target=True)
    Xtr, Xte = X_all.loc[tr_in.index], X_all.loc[te_in.index]
    ytr = tr_out.values
    et = ExtraTreesRegressor(n_estimators=500, n_jobs=3, random_state=0).fit(Xtr, ytr)
    gb = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.02, num_leaves=15, min_child_samples=5,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=3, verbose=-1).fit(Xtr, ytr)
    p1, p2 = et.predict(Xte), gb.predict(Xte)
    for k, p in [("et", p1), ("lgb", p2), ("avg", (p1+p2)/2)]:
        res[k].append(float(np.mean(np.abs(p - te_out.values))))
    print("fold", fold, {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
summary = {k: {"mean_mae": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in res.items()}
print(json.dumps({k: round(v["mean_mae"], 3) for k, v in summary.items()}), "time", round(time.time()-t0, 1), "s")
json.dump(summary, open(os.path.join(OUT, f"{TASK}_s1.json"), "w"), indent=1)
