"""expt_gap v2: label-free physics descriptors only (inner CV: kNN target features hurt both stages),
no-kNN metal classifiers (LGB x2, XGB, ET) + positive-only log1p-target regressors (LGB x2, ET, XGB, CB),
level-2 = logistic stack for p0, L1-optimal convex blend for the positive median, Bayes-optimal L1 hurdle.
Level-2 is fit on nested inner 5-fold OOF predictions of the training fold only."""
import sys, json, numpy as np
sys.path.insert(0, "/home/ubuntu/baku_matbench/verified/matbench_expt_gap/frozen_v2")
import fx_lib as L
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
DEL = 0.15

def _imp(A, B):
    med = np.nan_to_num(np.nanmedian(A, 0)); return np.where(np.isnan(A), med, A), np.where(np.isnan(B), med, B)

def base(A, y, B):
    m = (y == 0).astype(float); pos = y > 0; Ap, lp = A[pos], np.log1p(y[pos]); Ai, Bi = _imp(A, B)
    clf = [L.lgb_fit_predict(A, m, B, "clf"), L.lgb_fit_predict(A, m, B, "clf", seed=2, colsample_bytree=0.5), L.xgb_fit_predict(A, m, B, "clf"),
           ExtraTreesClassifier(500, max_features=0.5, criterion="entropy", n_jobs=L.NJ, random_state=0).fit(Ai, m).predict_proba(Bi)[:, 1]]
    reg = [L.lgb_fit_predict(Ap, lp, B, "l2"), L.lgb_fit_predict(Ap, lp, B, "l2", n=1200, learning_rate=0.02),
           ExtraTreesRegressor(400, max_features=0.3, n_jobs=L.NJ, random_state=0).fit(Ai[pos], lp).predict(Bi),
           L.xgb_fit_predict(Ap, lp, B, "l2"), L.cb_fit_predict(Ap, lp, B, "l2", n=1000)]
    return np.column_stack(clf), np.expm1(np.column_stack(reg))

class Hurdle:
    def fit(self, Pc, Pp, y):
        m = (y == 0).astype(float); pos = y > 0
        self.cs = L.ClfStack().fit(Pc, m); self.w = L._l1_weights(Pp[pos], y[pos])
        e = np.log(y[pos] + DEL) - np.log(np.maximum(Pp[pos] @ self.w, 0) + DEL)
        self.taus = np.linspace(0, 0.5, 26); self.Q = np.quantile(e, np.maximum(self.taus, 0.005)); return self
    def predict(self, Pc, Pp):
        p0 = self.cs.predict(Pc); mp = np.maximum(Pp @ self.w, 0)
        tau = np.clip((0.5 - p0)/np.maximum(1 - p0, 1e-6), 0, 0.5)
        h = (mp + DEL)*np.exp(np.interp(tau, self.taus, self.Q)) - DEL
        return np.where(p0 >= 0.5, 0.0, np.maximum(h, 0.0))

def fit_predict(task_name, fold, train_inputs, train_outputs, test_inputs, tag="gap_v2"):
    y = np.asarray(train_outputs).astype(float); n = len(y); m = (y == 0).astype(float)
    X = L.geometry(list(train_inputs) + list(test_inputs), n)["X"]      # label-free
    Pc = np.zeros((n, 4)); Pp = np.zeros((n, 5))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X[:n], m):
        Pc[b], Pp[b] = base(X[a], y[a], X[b])
    Pc = np.clip(Pc, 1e-4, 1 - 1e-4)
    cv = np.zeros(n)                                                    # cross-fitted level-2 => honest inner-CV score
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Pc, m):
        cv[b] = Hurdle().fit(Pc[a], Pp[a], y[a]).predict(Pc[b], Pp[b])
    info = dict(task=task_name, tag=f"{tag}_fold{fold}", inner_cv_mae=float(np.abs(cv - y).mean()))
    L.log(json.dumps(info)); open(f"{L.FX.ROOT}/logs/fx_inner_cv.jsonl", "a").write(json.dumps(info) + "\n")
    Tc, Tp = base(X[:n], y, X[n:])
    return Hurdle().fit(Pc, Pp, y).predict(np.clip(Tc, 1e-4, 1 - 1e-4), Tp)
