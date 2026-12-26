"""Pre-registered phonons physics rule (multitask PROTOCOL.md, Amendment D).

Features: three MLIP phonon-DOS proxies (last_peak, wmax_mesh, q99) from spike/phys_phonons.py, plus matminer.
For each official outer fold, three candidates are scored by 5-fold inner CV on the outer training rows only:
  lin  : ordinary least-squares calibration y ~ a + b1*last_peak + b2*wmax_mesh + b3*q99
  tpf  : TabPFN v2 (8 estimators, median) on the 3 proxies + matminer
  res  : TabPFN v2 on the same features predicting y - p, where p is the inner-train linear calibration
         on the single proxy with the lowest inner-train MAE (chosen on the training rows of that fit)
The candidate with the lowest mean inner MAE is refit on the full outer training rows and predicts the test rows.
Missing proxies (none expected) are filled with the training median. Seed 0. Test labels are read only to score.
Usage: python phys_phonon_fit.py [--folds 0,1,2,3,4]
"""
import json, os, sys, time, threading
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd, psutil, torch
from sklearn.model_selection import KFold
from matbench.bench import MatbenchBenchmark

torch.set_num_threads(3)
OUT = os.path.join(os.path.dirname(__file__), "out")
TASK, PROX, NEST, PB, SEED = "matbench_phonons", ["last_peak", "wmax_mesh", "q99"], 8, 50, 0
PR = psutil.Process()

def guard():
    while True:
        if PR.memory_info().rss > 3.7e9:
            print("ABORT rss", PR.memory_info().rss / 1e9, flush=True); os._exit(3)
        time.sleep(0.2)
threading.Thread(target=guard, daemon=True).start()

mb = MatbenchBenchmark(autoload=False, subset=[TASK]); task = list(mb.tasks)[0]; task.load()
Xm = pd.read_parquet(os.path.join(OUT, f"{TASK}_matminer.parquet"))
P = pd.read_parquet(os.path.join(OUT, f"{TASK}_phys_phonon.parquet"))[PROX]

def tabpfn(A, y, B):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", random_state=SEED,
                                                   n_estimators=NEST, ignore_pretraining_limits=True)
    m.fit(A, y)
    out = np.concatenate([m.predict(B[i:i + PB], output_type="median") for i in range(0, len(B), PB)])
    del m; torch.cuda.empty_cache(); return out

def lin_fit(Ptr, y):
    A = np.column_stack([np.ones(len(Ptr)), Ptr]); return np.linalg.lstsq(A, y, rcond=None)[0]
def lin_pred(c, P_): return np.column_stack([np.ones(len(P_)), P_]) @ c

def predict(kind, idx_tr, idx_te):
    y = task.df.loc[idx_tr, task.df.columns[-1]].to_numpy(float)
    med = P.loc[idx_tr].median()
    Ptr, Pte = P.loc[idx_tr].fillna(med).to_numpy(), P.loc[idx_te].fillna(med).to_numpy()
    if kind == "lin":
        return lin_pred(lin_fit(Ptr, y), Pte)
    A = np.hstack([Xm.loc[idx_tr].to_numpy(float), Ptr]); B = np.hstack([Xm.loc[idx_te].to_numpy(float), Pte])
    if kind == "tpf":
        return tabpfn(A, y, B)
    errs = [np.abs(lin_pred(lin_fit(Ptr[:, [j]], y), Ptr[:, [j]]) - y).mean() for j in range(len(PROX))]
    j = int(np.argmin(errs)); c = lin_fit(Ptr[:, [j]], y)
    base_tr, base_te = lin_pred(c, Ptr[:, [j]]), lin_pred(c, Pte[:, [j]])
    return base_te + tabpfn(A, y - base_tr, B)

folds = [int(f) for f in sys.argv[sys.argv.index("--folds") + 1].split(",")] if "--folds" in sys.argv else range(5)
res = {}
for fold in folds:
    t0 = time.time()
    tr = task.get_train_and_val_data(fold, as_type="df").index
    ytr = task.df.loc[tr, task.df.columns[-1]].to_numpy(float)
    inner = {k: [] for k in ("lin", "tpf", "res")}
    for itr, ite in KFold(5, shuffle=True, random_state=SEED).split(tr):
        for k in inner:
            inner[k].append(float(np.abs(predict(k, tr[itr], tr[ite]) - ytr[ite]).mean()))
    imae = {k: float(np.mean(v)) for k, v in inner.items()}; best = min(imae, key=imae.get)
    te = task.get_test_data(fold, as_type="df", include_target=False).index
    p = predict(best, tr, te)
    yte = task.df.loc[te, task.df.columns[-1]].to_numpy(float)
    mae = float(np.abs(p - yte).mean())
    res[fold] = dict(inner={k: round(v, 3) for k, v in imae.items()}, choice=best, test_mae=round(mae, 3))
    pd.Series(p, index=te).to_json(os.path.join(OUT, f"pred_phonons_physrule_fold{fold}.json"))
    print(f"fold {fold} inner {res[fold]['inner']} choice {best} TEST {mae:.2f}  {time.time() - t0:.0f}s rss {PR.memory_info().rss / 1e9:.2f}", flush=True)
if len(res) == 5:
    print("MEAN", round(float(np.mean([r["test_mae"] for r in res.values()])), 3))
json.dump(res, open(os.path.join(OUT, "phys_phonon_fit_" + "_".join(map(str, folds)) + ".json"), "w"), indent=1)
