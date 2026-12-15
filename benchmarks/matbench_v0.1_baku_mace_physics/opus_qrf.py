import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
class QuantileForest:
    """Meinshausen quantile regression forest on top of ET/RF; predicts weighted quantile (median default)."""
    def __init__(self, kind='et', q=0.5, n_estimators=500, mix=0.0, **kw):
        self.kind, self.q, self.mix = kind, q, mix
        cls = ExtraTreesRegressor if kind == 'et' else RandomForestRegressor
        self.m = cls(n_estimators=n_estimators, n_jobs=1, **kw)
    def fit(self, X, y):
        self.m.fit(X, y); self.y = np.asarray(y, float)
        self.leaves = self.m.apply(X)
        return self
    def weights(self, X):
        L = self.m.apply(X); n = len(self.y); W = np.zeros((len(X), n))
        for t in range(L.shape[1]):
            eq = (L[:, t][:, None] == self.leaves[:, t][None, :]).astype(float)
            W += eq / eq.sum(1, keepdims=True)
        return W / L.shape[1]
    def predict(self, X, q=None):
        q = self.q if q is None else q
        W = self.weights(X); o = np.argsort(self.y); ys = self.y[o]
        cw = np.cumsum(W[:, o], 1)
        med = ys[np.minimum((cw < q).sum(1), len(ys)-1)]
        if self.mix > 0: med = (1-self.mix)*med + self.mix*(W @ self.y)
        return med

class LocalLinearForest(QuantileForest):
    """Forest-proximity weighted local ridge regression (Friedberg et al. LLF), optional blend with weighted median."""
    def __init__(self, lam=1.0, med_mix=0.0, Z=None, **kw):
        super().__init__(**kw); self.lam, self.med_mix = lam, med_mix
    def fit(self, X, y, Z=None):
        super().fit(X, y)
        Z = X if Z is None else Z
        self.mu = Z.mean(0); self.sd = Z.std(0) + 1e-9; self.Z = (Z - self.mu) / self.sd
        return self
    def predict(self, X, Z=None):
        Z = X if Z is None else Z
        W = self.weights(X); Zt = (Z - self.mu) / self.sd; out = np.zeros(len(X))
        n, d = self.Z.shape
        for i in range(len(X)):
            w = W[i]; D = np.hstack([np.ones((n, 1)), self.Z - Zt[i]])
            A = D.T @ (D * w[:, None]); A[1:, 1:] += self.lam * np.eye(d)
            beta = np.linalg.solve(A, D.T @ (w * self.y)); out[i] = beta[0]
        if self.med_mix > 0:
            o = np.argsort(self.y); cw = np.cumsum(W[:, o], 1)
            med = self.y[o][np.minimum((cw < 0.5).sum(1), n-1)]
            out = (1-self.med_mix)*out + self.med_mix*med
        return out
