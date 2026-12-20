"""Honest protocol: for each official outer fold, choose the recipe ONLY by inner 5-fold CV on that fold's TRAIN,
then refit on full TRAIN and predict TEST once. Candidates = TabPFN-v2 on different feature sets (+ top-k ensembles).
Usage: s4_nested.py TASK emb1,emb2,...   (embedding parquet names: <TASK>_<emb>.parquet in out/)"""
import os, sys, time, json, warnings, itertools
os.environ.setdefault("OMP_NUM_THREADS", "3"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from matbench.bench import MatbenchBenchmark
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

TASK = sys.argv[1]; EMBS = sys.argv[2].split(",")
NPC = int(os.environ.get("NPC", "48")); NEST = int(os.environ.get("NEST", "8")); OTYPE = os.environ.get("OTYPE", "mean"); RAWE = os.environ.get("RAWE", "0") == "1"; SUBMIT = os.environ.get("SUBMIT", ""); SEED = int(os.environ.get("SEED", "0")); SAVEPRED = os.environ.get("SAVEPRED", "")
OUT = os.path.join(os.path.dirname(__file__), "out")
t0 = time.time()
mb = MatbenchBenchmark(autoload=False, subset=[TASK]); task = list(mb.tasks)[0]; task.load()
Xm = pd.read_parquet(os.path.join(OUT, f"{TASK}_matminer.parquet"))
E = {}
for e in EMBS:
    x = pd.read_parquet(os.path.join(OUT, f"{TASK}_{e}.parquet")); E[e] = x.loc[:, x.std() > 1e-12]

RAW = None
if RAWE and "orb" in E:
    RAW = E["orb"][["orb_1024"]].copy()
    E["orb"] = E["orb"].drop(columns=["orb_1024"])
def feats(idx_tr, idx_te, combo):
    A, B = [Xm.loc[idx_tr].values], [Xm.loc[idx_te].values]
    if RAWE and RAW is not None:  # MLIP energy/atom of the monolayer, kept raw (not PCA'd)
        A.append(RAW.loc[idx_tr].values); B.append(RAW.loc[idx_te].values)
    for e in combo:
        sc = StandardScaler().fit(E[e].loc[idx_tr]); p = PCA(n_components=NPC, random_state=SEED).fit(sc.transform(E[e].loc[idx_tr]))
        A.append(p.transform(sc.transform(E[e].loc[idx_tr]))); B.append(p.transform(sc.transform(E[e].loc[idx_te])))
    return np.hstack(A), np.hstack(B)

def fitpred(A, y, B, seed=None):
    seed = SEED if seed is None else seed
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", random_state=seed,
                                                   n_estimators=NEST, ignore_pretraining_limits=True)
    return m.fit(A, y).predict(B, output_type=OTYPE)

CANDS = [()] + [(e,) for e in EMBS] + ([tuple(EMBS)] if len(EMBS) > 1 else [])
names = ["mm+" + "+".join(c) if c else "mm" for c in CANDS]
outer, log = [], []; PRED = {}
for fold in task.folds:
    tr, ytr = task.get_train_and_val_data(fold); te, yte = task.get_test_data(fold, include_target=True)
    ytr, yte = ytr.values, yte.values
    # inner CV predictions on TRAIN for each candidate
    oof = {n: np.zeros(len(tr)) for n in names}
    for itr, iva in KFold(5, shuffle=True, random_state=fold + 1000 * SEED).split(tr):
        for c, n in zip(CANDS, names):
            A, B = feats(tr.index[itr], tr.index[iva], c); oof[n][iva] = fitpred(A, ytr[itr], B)
    inner = {n: float(np.mean(np.abs(oof[n] - ytr))) for n in names}
    # candidate ensembles: mean of top-k single candidates by inner MAE
    ranked = sorted(names, key=inner.get)
    for k in range(2, len(names) + 1):
        inner[f"top{k}"] = float(np.mean(np.abs(np.mean([oof[n] for n in ranked[:k]], 0) - ytr)))
    choice = min(inner, key=inner.get)
    use = ranked[:int(choice[3:])] if choice.startswith("top") else [choice]
    preds = []
    for n in use:
        c = CANDS[names.index(n)]; A, B = feats(tr.index, te.index, c); preds.append(fitpred(A, ytr, B))
    p = np.mean(preds, 0); m = float(np.mean(np.abs(p - yte))); outer.append(m)
    if SAVEPRED: PRED[fold] = dict(zip(te.index, map(float, p)))
    if SUBMIT: task.record(fold, p, params={"choice": choice, "used": use, "inner_mae": inner[choice]})
    log.append({"fold": fold, "inner": inner, "choice": choice, "used": use, "test_mae": m})
    print("fold", fold, "choice", choice, use, "inner", round(inner[choice], 2), "TEST", round(m, 2), round(time.time() - t0), "s", flush=True)
print(f"NESTED {TASK} mean MAE {np.mean(outer):.3f} ± {np.std(outer):.2f}  total {round(time.time()-t0)} s")
if SAVEPRED:
    json.dump(PRED, open(SAVEPRED, "w"))
if SUBMIT:
    os.makedirs(SUBMIT, exist_ok=True); mb.to_file(os.path.join(SUBMIT, "results.json.gz")); print("saved", SUBMIT)
json.dump({"task": TASK, "embs": EMBS, "npc": NPC, "n_estimators": NEST, "output_type": OTYPE, "mean_mae": float(np.mean(outer)),
           "std": float(np.std(outer)), "folds": log}, open(os.path.join(OUT, f"{TASK}_s4_{'+'.join(EMBS)}_{OTYPE}_n{NEST}{'_rawe' if RAWE else ''}.json"), "w"), indent=1)
