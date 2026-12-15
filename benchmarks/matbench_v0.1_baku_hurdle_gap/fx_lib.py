"""Shared library: leakage-free nested stacking for matbench composition tasks.
Everything label-dependent is fit only on (train_inputs, train_outputs) handed to run_fold()."""
import sys, os, time, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fx_feats as FX
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold
NJ = 3
K = 10

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True, file=sys.stderr)

# ---------------------------------------------------------------- label-free geometry
def geometry(formulas, n_train):
    names, X = FX.get_features(list(formulas))
    names = np.array(names)
    X = np.where(np.isfinite(X), X, np.nan).astype(np.float32)
    ef = X[:, np.char.startswith(names, "ef|")]
    ef = np.nan_to_num(ef)
    D1 = cdist(ef, ef, "cityblock").astype(np.float32)
    pres = (ef > 0).astype(np.float32)
    inter = pres @ pres.T; nel = pres.sum(1)
    same = (inter == nel[:, None]) & (inter == nel[None, :])
    # physics-descriptor space, standardised with TRAIN statistics only (unsupervised)
    sel = np.array([n.startswith(("mag|MagpieData mean", "mag|MagpieData avg_dev", "mag|MagpieData maximum", "mag|MagpieData minimum")) for n in names])
    M = X[:, sel].astype(np.float64)
    mu = np.nanmean(M[:n_train], 0); sd = np.nanstd(M[:n_train], 0); sd[sd == 0] = 1
    M = np.nan_to_num((M - mu)/sd)
    D2 = (cdist(M, M, "euclidean")/np.sqrt(M.shape[1])).astype(np.float32)
    # drop duplicated / constant columns (decided on train rows, label-free)
    keep = ~np.char.startswith(names, "mer|") | np.array(["fraction" not in n for n in names])
    v = np.nanstd(X[:n_train], 0); keep &= np.nan_to_num(v) > 0
    return dict(X=X[:, keep], names=names[keep], D=[D1, D2], same=same)

def _knn_space(D, yq_ref, ismetal_ref, tag):
    """D: [nq, nref] distances (self already inf). returns feature block."""
    nq, nr = D.shape
    k = min(K, nr - 1)
    idx = np.argpartition(D, k, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, 1); o = np.argsort(d, 1)
    idx = np.take_along_axis(idx, o, 1); d = np.take_along_axis(d, o, 1)
    y = yq_ref[idx]; m = ismetal_ref[idx]
    F = {}
    for j in (0, 1, 2, 4, k-1): F[f"d{j+1}"] = d[:, j]
    for j in (0, 1, 2): F[f"y{j+1}"] = y[:, j]; F[f"m{j+1}"] = m[:, j]
    sc = np.median(d[:, 0]) + 1e-3 if False else (0.05 if tag == "ef" else 0.1)
    for kk in (3, 5, k):
        w = 1.0/(d[:, :kk] + sc*0.4)
        F[f"wy{kk}"] = (w*y[:, :kk]).sum(1)/w.sum(1); F[f"wm{kk}"] = (w*m[:, :kk]).sum(1)/w.sum(1)
    F["ystd5"] = y[:, :5].std(1); F["ymax5"] = y[:, :5].max(1); F["ymin5"] = y[:, :5].min(1); F["ymed5"] = np.median(y[:, :5], 1)
    for h in (sc, 4*sc):
        w = np.exp(-d/h)
        F[f"ky{h:g}"] = (w*y).sum(1)/(w.sum(1) + 1e-9); F[f"km{h:g}"] = (w*m).sum(1)/(w.sum(1) + 1e-9); F[f"kw{h:g}"] = w.sum(1)
    pos = (m < 0.5)
    w = pos/(d + sc*0.4)
    F["wypos"] = np.where(w.sum(1) > 0, (w*y).sum(1)/(w.sum(1) + 1e-12), np.nan)
    dpos = np.where(pos, d, np.inf).min(1); F["dpos1"] = np.where(np.isfinite(dpos), dpos, 9.0)
    dmet = np.where(~pos, d, np.inf).min(1); F["dmet1"] = np.where(np.isfinite(dmet), dmet, 9.0)
    return {f"knn_{tag}_{a}": b for a, b in F.items()}

def knn_features(G, q_idx, ref_idx, y_all, metal_all, loo):
    """kNN target features for rows q_idx using labelled rows ref_idx only. loo=True -> q_idx==ref_idx, self excluded."""
    out = {}
    yr = y_all[ref_idx]; mr = metal_all[ref_idx]
    for D, tag in zip(G["D"], ("ef", "mg")):
        Dq = D[np.ix_(q_idx, ref_idx)].copy()
        if loo: np.fill_diagonal(Dq, np.inf)
        out.update(_knn_space(Dq, yr, mr, tag))
    S = G["same"][np.ix_(q_idx, ref_idx)].astype(np.float32)
    if loo: np.fill_diagonal(S, 0)
    cnt = S.sum(1)
    out["set_cnt"] = cnt
    out["set_y"] = np.where(cnt > 0, (S @ yr)/np.maximum(cnt, 1), np.nan)
    out["set_m"] = np.where(cnt > 0, (S @ mr)/np.maximum(cnt, 1), np.nan)
    Dq = G["D"][0][np.ix_(q_idx, ref_idx)]
    Dm = np.where(S > 0, Dq, np.inf)
    if loo: np.fill_diagonal(Dm, np.inf)
    j = Dm.argmin(1); has = np.isfinite(Dm.min(1))
    out["set_y1"] = np.where(has, yr[j], np.nan); out["set_d1"] = np.where(has, Dm.min(1), np.nan)
    names = list(out)
    return names, np.column_stack([out[n] for n in names]).astype(np.float32)

# ---------------------------------------------------------------- base learners
def lgb_fit_predict(Xa, ya, Xb, kind, seed=0, alpha=None, n=500, **kw):
    import lightgbm as lgb
    p = dict(n_estimators=n, learning_rate=0.04, num_leaves=31, min_child_samples=5, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.25, reg_lambda=1.0, n_jobs=NJ, random_state=seed, verbose=-1, max_bin=127)
    p.update(kw)
    if kind == "clf":
        m = lgb.LGBMClassifier(**p).fit(Xa, ya); return m.predict_proba(Xb)[:, 1]
    obj = {"l1": "l1", "l2": "l2", "q": "quantile", "huber": "huber"}[kind]
    if kind == "q": p["alpha"] = alpha
    m = lgb.LGBMRegressor(objective=obj, **p).fit(Xa, ya); return m.predict(Xb)

def et_fit_predict(Xa, ya, Xb, kind, seed=0, n=300):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    med = np.nanmedian(Xa, 0); med = np.nan_to_num(med)
    A = np.where(np.isnan(Xa), med, Xa); B = np.where(np.isnan(Xb), med, Xb)
    if kind == "clf":
        m = ExtraTreesClassifier(n, max_features=0.15, min_samples_leaf=1, n_jobs=NJ, random_state=seed).fit(A, ya)
        return m.predict_proba(B)[:, 1]
    m = ExtraTreesRegressor(n, max_features=0.3, min_samples_leaf=1, n_jobs=NJ, random_state=seed).fit(A, ya)
    return m.predict(B)

def xgb_fit_predict(Xa, ya, Xb, kind, seed=0, n=500):
    import xgboost as xgb
    p = dict(n_estimators=n, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.3, min_child_weight=1,
             n_jobs=NJ, random_state=seed, tree_method="hist", max_bin=128)
    if kind == "clf":
        return xgb.XGBClassifier(**p).fit(Xa, ya).predict_proba(Xb)[:, 1]
    return xgb.XGBRegressor(objective="reg:absoluteerror" if kind == "l1" else "reg:squarederror", **p).fit(Xa, ya).predict(Xb)

def cb_fit_predict(Xa, ya, Xb, kind, seed=0, n=600):
    import catboost as cb
    p = dict(iterations=n, learning_rate=0.06, depth=6, rsm=0.15, thread_count=NJ, random_seed=seed, verbose=0, allow_writing_files=False)
    if kind == "clf":
        return cb.CatBoostClassifier(**p).fit(Xa, ya).predict_proba(Xb)[:, 1]
    return cb.CatBoostRegressor(loss_function="MAE" if kind == "l1" else "RMSE", **p).fit(Xa, ya).predict(Xb)

# ---------------------------------------------------------------- level-1: nested OOF + test predictions
def _logit(p):
    p = np.clip(p, 1e-5, 1-1e-5); return np.log(p/(1-p))

def base_models(task, cfg):
    """list of (name, fn(A, y, metal, B) -> pred on B)."""
    L = []
    fams = cfg.get("fams", ["lgb", "et", "xgb"])
    FN = dict(lgb=lgb_fit_predict, et=et_fit_predict, xgb=xgb_fit_predict, cb=cb_fit_predict)
    for f in fams:
        L.append((f"clf_{f}", lambda A, y, m, B, f=f: FN[f](A, m, B, "clf")))
    if task == "matbench_expt_gap":
        for f in cfg.get("dir_fams", ["lgb"]):
            L.append((f"dir_l1_{f}", lambda A, y, m, B, f=f: FN[f](A, y, B, "l1")))
        L.append(("dir_l2_lgb", lambda A, y, m, B: lgb_fit_predict(A, y, B, "l2")))
        for f in cfg.get("pos_fams", ["lgb", "et"]):
            kind = "l2" if f == "et" else "l1"
            L.append((f"pos_{f}", lambda A, y, m, B, f=f, kind=kind: FN[f](A[m < 0.5], y[m < 0.5], B, kind)))
        L.append(("pos_log_lgb", lambda A, y, m, B: np.expm1(lgb_fit_predict(A[m < 0.5], np.log1p(y[m < 0.5]), B, "l2"))))
        for a in cfg.get("q_alphas", []):
            L.append((f"posq{int(a*100):02d}_lgb", lambda A, y, m, B, a=a: lgb_fit_predict(A[m < 0.5], y[m < 0.5], B, "q", alpha=a, n=400)))
    return L

def level1(task, tr_f, y, te_f, cfg):
    ntr, nte = len(tr_f), len(te_f)
    G = geometry(list(tr_f) + list(te_f), ntr)
    y = np.asarray(y, float)
    metal = (y == 0).astype(float) if task == "matbench_expt_gap" else y.copy()
    ya = np.concatenate([y, np.full(nte, np.nan)]); ma = np.concatenate([metal, np.full(nte, np.nan)])
    X = G["X"]
    tr = np.arange(ntr); te = np.arange(ntr, ntr + nte)
    skf = StratifiedKFold(cfg.get("inner", 5), shuffle=True, random_state=cfg.get("seed", 0))
    stages = [(tr[a], tr[b]) for a, b in skf.split(tr, metal)]
    if nte: stages.append((tr, te))
    models = base_models(task, cfg)
    P = {n: np.full(ntr + nte, np.nan) for n, _ in models}
    KN = None
    use_knn = cfg.get("knn", True)
    for si, (ref, q) in enumerate(stages):
        t0 = time.time()
        if use_knn:
            kn_names, kr = knn_features(G, ref, ref, ya, ma, True)
            _, kq = knn_features(G, q, ref, ya, ma, False)
            A = np.hstack([X[ref], kr]); B = np.hstack([X[q], kq])
            if KN is None: KN = np.full((ntr + nte, kq.shape[1]), np.nan, np.float32)
            KN[q] = kq
        else:
            A, B = X[ref], X[q]; kn_names = []
        for n, fn in models:
            P[n][q] = fn(A, ya[ref], ma[ref], B)
        log(f"[{task}] stage {si+1}/{len(stages)} done in {time.time()-t0:.0f}s  dim={A.shape}")
    names = [n for n, _ in models]
    M = np.column_stack([P[n] for n in names])
    extra = {}
    if use_knn:
        for n in ("knn_ef_wy5", "knn_ef_wm5", "knn_ef_d1", "knn_ef_y1", "knn_mg_wy5", "knn_mg_wm5", "set_cnt"):
            extra[n] = KN[:, kn_names.index(n)]
    return dict(names=names, oof=M[:ntr], test=M[ntr:], y=y, metal=metal,
                ex_names=list(extra), ex_oof=np.column_stack(list(extra.values()))[:ntr] if extra else None,
                ex_test=np.column_stack(list(extra.values()))[ntr:] if extra else None)

# ---------------------------------------------------------------- level-2 combiners (fit on OOF rows only)
def _cols(L1, pre):
    return [i for i, n in enumerate(L1["names"]) if n.startswith(pre)]

class ClfStack:
    def fit(self, P, m):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(_logit(P), m); return self
    def predict(self, P):
        return self.lr.predict_proba(_logit(P))[:, 1]

def _l1_weights(P, y):
    """convex weights minimising MAE."""
    from scipy.optimize import minimize
    k = P.shape[1]
    if k == 1: return np.ones(1)
    f = lambda w: np.abs(P @ (np.abs(w)/np.abs(w).sum()) - y).mean()
    best = None
    for s in range(3):
        w0 = np.ones(k)/k if s == 0 else np.random.RandomState(s).dirichlet(np.ones(k))
        r = minimize(f, w0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-6))
        if best is None or r.fun < best.fun: best = r
    return np.abs(best.x)/np.abs(best.x).sum()

class GapStack:
    """hurdle (Bayes-optimal L1 median of zero-inflated mixture) + direct L1 + L1 meta-GBM, blended."""
    def __init__(self, L1, cfg): self.ic = _cols(L1, "clf_"); self.ip = [i for i in _cols(L1, "pos_") ]; self.idr = _cols(L1, "dir_l1"); self.cfg = cfg
    DEL = 0.15
    def _hurdle(self, p0, mpos, Q=None):
        Q = self.Q if Q is None else Q
        tau = np.clip((0.5 - p0)/np.maximum(1 - p0, 1e-6), 0, 0.5)
        e = np.interp(tau, self.taus, Q)
        h = (np.maximum(mpos, 0) + self.DEL)*np.exp(e) - self.DEL
        return np.where(p0 >= 0.5, 0.0, np.maximum(h, 0.0))
    def _meta_feats(self, P, EX, p0, mpos, h):
        cols = [P, p0[:, None], mpos[:, None], h[:, None], (mpos*(1-p0))[:, None]]
        if EX is not None: cols.append(EX)
        return np.hstack(cols)
    def fit(self, P, EX, y):
        metal = (y == 0).astype(float); pos = y > 0
        self.cs = ClfStack().fit(P[:, self.ic], metal); p0 = self.cs.predict(P[:, self.ic])
        self.wp = _l1_weights(P[pos][:, self.ip], y[pos]); mpos = P[:, self.ip] @ self.wp
        e = np.log(y[pos] + self.DEL) - np.log(np.maximum(mpos[pos], 0) + self.DEL)
        self.taus = np.linspace(0, 0.5, 26)
        self.Q = np.quantile(e, np.maximum(self.taus, 0.005))
        h = self._hurdle(p0, mpos)
        self.wd = _l1_weights(P[:, self.idr], y); d = P[:, self.idr] @ self.wd
        Z = self._meta_feats(P, EX, p0, mpos, h)
        # cross-fitted meta GBM for blend weights; refit on all rows for test
        meta_oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(Z, metal):
            meta_oof[b] = self._meta(Z[a], y[a], Z[b])
        self.Z, self.y = Z, y
        C = np.column_stack([h, np.maximum(d, 0), np.maximum(meta_oof, 0)])
        self.wb = _l1_weights(C, y)
        b = C @ self.wb
        ths = np.linspace(0, 0.5, 26)
        sc = [np.abs(np.where((b < t), 0, b) - y).mean() for t in ths]
        self.t = ths[int(np.argmin(sc))]
        self.info = dict(mae_hurdle=float(np.abs(h - y).mean()), mae_direct=float(np.abs(np.maximum(d, 0) - y).mean()),
                         mae_meta=float(np.abs(np.maximum(meta_oof, 0) - y).mean()), mae_blend=float(min(sc)), wb=self.wb.round(3).tolist(), t=float(self.t),
                         mae_pos=float(np.abs(mpos[pos] - y[pos]).mean()), wp=self.wp.round(3).tolist())
        return self
    def _meta(self, Za, ya, Zb):
        return lgb_fit_predict(Za, ya, Zb, "l1", n=300, learning_rate=0.03, num_leaves=8, min_child_samples=20, colsample_bytree=0.7, reg_lambda=5.0)
    def predict(self, P, EX):
        p0 = self.cs.predict(P[:, self.ic]); mpos = P[:, self.ip] @ self.wp
        h = self._hurdle(p0, mpos); d = np.maximum(P[:, self.idr] @ self.wd, 0)
        meta = np.maximum(self._meta(self.Z, self.y, self._meta_feats(P, EX, p0, mpos, h)), 0)
        b = np.column_stack([h, d, meta]) @ self.wb
        return np.where(b < self.t, 0, b)

def combine(task, L1, cfg, tag="x"):
    """returns test predictions; logs a fully cross-fitted inner-CV score of the level-2 pipeline."""
    from sklearn.metrics import roc_auc_score
    y, metal = L1["y"], L1["metal"]; P, T = L1["oof"], L1["test"]
    info = {"task": task, "tag": tag}
    for i, n in enumerate(L1["names"]):
        info["base_" + n] = float(roc_auc_score(metal, P[:, i])) if n.startswith("clf") else float(np.abs(np.maximum(P[:, i], 0) - y).mean()) if not n.startswith("pos") else float(np.abs(P[y > 0, i] - y[y > 0]).mean())
    cv = np.zeros(len(y))
    folds = list(StratifiedKFold(5, shuffle=True, random_state=7).split(P, metal))
    if task == "matbench_expt_gap":
        EXo, EXt = L1["ex_oof"], L1["ex_test"]
        if cfg.get("cv_report", True):
            for a, b in folds:
                cv[b] = GapStack(L1, cfg).fit(P[a], None if EXo is None else EXo[a], y[a]).predict(P[b], None if EXo is None else EXo[b])
            info["inner_cv_mae"] = float(np.abs(cv - y).mean())
        gs = GapStack(L1, cfg).fit(P, EXo, y); info.update(gs.info)
        pred = gs.predict(T, EXt) if len(T) else None
    else:
        ic = _cols(L1, "clf_")
        for a, b in folds:
            cv[b] = ClfStack().fit(P[a][:, ic], metal[a]).predict(P[b][:, ic])
        info["inner_cv_auc_stack"] = float(roc_auc_score(metal, cv))
        info["inner_cv_auc_mean"] = float(roc_auc_score(metal, _logit(P[:, ic]).mean(1)))
        # matbench scores "rocauc" on labels thresholded at 0.5 (== balanced accuracy): learn the cut on cross-fitted OOF only
        from sklearn.metrics import balanced_accuracy_score
        ths = np.linspace(0.25, 0.75, 51)
        ba = np.array([balanced_accuracy_score(metal > 0.5, cv > t) for t in ths])
        sm = np.convolve(np.pad(ba, 2, mode="edge"), np.ones(5)/5, mode="valid")
        t = float(ths[int(np.argmax(sm))]) if cfg.get("tune_thresh", True) else 0.5
        info.update(inner_cv_ba_at_0p5=float(balanced_accuracy_score(metal > 0.5, cv > 0.5)), inner_cv_ba_tuned=float(ba.max()), thresh=t)
        if len(T):
            p = ClfStack().fit(P[:, ic], metal).predict(T[:, ic])
            pred = 1/(1 + np.exp(-(_logit(p) - _logit(np.array([t]))[0])))
        else: pred = None
    log(json.dumps(info))
    with open(f"{FX.ROOT}/logs/fx_inner_cv.jsonl", "a") as f: f.write(json.dumps(info) + "\n")
    return pred, info

def fit_predict_generic(task, fold, train_inputs, train_outputs, test_inputs, cfg, tag):
    y = np.asarray(train_outputs).astype(float)
    L1 = level1(task, list(train_inputs), y, list(test_inputs), cfg)
    pred, info = combine(task, L1, cfg, tag=f"{tag}_fold{fold}")
    return pred
