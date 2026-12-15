"""Model zoo for crys_* tasks. Each fn(Xtr_df, ytr, Xte_df) -> preds. Everything fit on (Xtr, ytr) only."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/ubuntu/baku_matbench/runs')
from opus_qrf import QuantileForest

def clean(A, B):
    A = A.replace([np.inf, -np.inf], np.nan); B = B.replace([np.inf, -np.inf], np.nan)
    keep = A.columns[A.notna().mean() > 0.5]
    keep = [c for c in keep if A[c].nunique() > 1]
    med = A[keep].median()
    return A[keep].fillna(med).values.astype(np.float32), B[keep].fillna(med).values.astype(np.float32), keep

def STRUCT(A):  # structure-only columns
    return [c for c in A.columns if not c.startswith('c|')]

def wmedian(m, B, y):
    W = m.weights(B); o = np.argsort(y); cw = np.cumsum(W[:, o], 1)
    return y[o][np.minimum((cw < 0.5).sum(1), len(y) - 1)]

def qet(tf='log', mf=0.3, n=1000, cols=None, msl=1):
    def f(A, y, B):
        if cols is not None: A, B = A[cols(A)], B[cols(B)]
        a, b, _ = clean(A, B)
        t = {'log': np.log, 'sqrt': np.sqrt, 'raw': lambda v: v}[tf](y)
        m = QuantileForest('et', n_estimators=n, random_state=0, max_features=mf, min_samples_leaf=msl).fit(a, t)
        return wmedian(m, b, y)
    return f

def et_mean(tf='log', mf=0.3, n=1000):
    from sklearn.ensemble import ExtraTreesRegressor
    def f(A, y, B):
        a, b, _ = clean(A, B)
        m = ExtraTreesRegressor(n, max_features=mf, n_jobs=1, random_state=0).fit(a, np.log(y))
        return np.exp(m.predict(b))
    return f

def lgb_l1(tf='log', **kw):
    import lightgbm as lgb
    def f(A, y, B):
        a, b, _ = clean(A, B)
        p = dict(n_estimators=1500, learning_rate=0.02, num_leaves=15, min_child_samples=5, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.3, reg_lambda=1.0, objective='l1', n_jobs=1, verbose=-1, random_state=0); p.update(kw)
        if tf == 'log':
            m = lgb.LGBMRegressor(**p).fit(a, np.log(y)); return np.exp(m.predict(b))
        m = lgb.LGBMRegressor(**p).fit(a, y); return m.predict(b)
    return f

def cat_mae(tf='log', **kw):
    from catboost import CatBoostRegressor
    def f(A, y, B):
        a, b, _ = clean(A, B)
        p = dict(iterations=2000, learning_rate=0.03, depth=6, loss_function='MAE', thread_count=1, verbose=0, random_seed=0,
                 rsm=0.3); p.update(kw)
        m = CatBoostRegressor(**p).fit(a, np.log(y)); return np.exp(m.predict(b))
    return f

MODELS = {
    'qet_log': qet('log'), 'qet_sqrt': qet('sqrt'), 'qet_raw': qet('raw'),
    'qet_log_mf5': qet('log', mf=0.5), 'qet_log_mf15': qet('log', mf=0.15),
    'qet_log_struct': qet('log', cols=STRUCT),
    'et_log': et_mean(), 'lgb_log': lgb_l1('log'), 'cat_log': cat_mae('log'),
}

def qet_diel(tf='log1m', mf=0.3, n=600, msl=1):
    """dielectric: splits grown on log(n-1+eps); prediction = forest-weighted median of raw n."""
    def f(A, y, B):
        a, b, _ = clean(A, B)
        t = np.log(y - 1 + 0.05) if tf == 'log1m' else np.log(y)
        m = QuantileForest('et', n_estimators=n, random_state=0, max_features=mf, min_samples_leaf=msl).fit(a, t)
        return wmedian(m, b, y)
    return f
MODELS.update({'qetd_log1m': qet_diel('log1m'), 'qetd_log': qet_diel('log')})

def qet_ratio(base='mlip_lastpeak_tdos', mf=0.3, n=1000, msl=1, split='log', drop_comp=False):
    """phonons: anchor on MLIP phonon estimate b; splits grown on log(y/b); predict b_i * weighted-median(y_j/b_j).
    Falls back to plain log-y QET median where b is missing/non-positive."""
    def f(A, y, B):
        if drop_comp: A, B = A[STRUCT(A)], B[STRUCT(B)]
        ba = A[base].values.astype(float); bb = B[base].values.astype(float)
        oka = np.isfinite(ba) & (ba > 20); okb = np.isfinite(bb) & (bb > 20)
        a, b, _ = clean(A, B)
        r = y[oka] / ba[oka]
        t = np.log(r) if split == 'log' else (np.log(y[oka]) if split == 'logy' else r)
        m = QuantileForest('et', n_estimators=n, random_state=0, max_features=mf, min_samples_leaf=msl).fit(a[oka], t)
        out = np.zeros(len(B))
        if okb.any():
            W = m.weights(b[okb]); o = np.argsort(r); cw = np.cumsum(W[:, o], 1)
            out[okb] = bb[okb] * r[o][np.minimum((cw < 0.5).sum(1), len(r) - 1)]
        if (~okb).any():
            out[~okb] = qet('log', mf=mf, n=n)(A, y, B.iloc[np.where(~okb)[0]])
        return out
    return f
MODELS.update({'qr_tdos': qet_ratio('mlip_lastpeak_tdos'), 'qr_wmax': qet_ratio('mlip_wmax'),
               'qr_s5': qet_ratio('mlip_lastpeak_s5'), 'qr_s10': qet_ratio('mlip_lastpeak_s10'),
               'qr_wp99': qet_ratio('mlip_wp99'), 'qr_tdos_logy': qet_ratio('mlip_lastpeak_tdos', split='logy'),
               'qr_tdos_mf5': qet_ratio('mlip_lastpeak_tdos', mf=0.5), 'qr_tdos_struct': qet_ratio('mlip_lastpeak_tdos', drop_comp=True),
               'qet_log_mlip': qet('log')})

def lgbd(tf='log1m', **kw):
    import lightgbm as lgb
    def f(A, y, B):
        a, b, _ = clean(A, B)
        p = dict(n_estimators=2000, learning_rate=0.02, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.3, reg_lambda=1.0, objective='l1', n_jobs=1, verbose=-1, random_state=0); p.update(kw)
        if tf == 'log1m':
            m = lgb.LGBMRegressor(**p).fit(a, np.log(y - 1 + 0.05)); return np.exp(m.predict(b)) + 1 - 0.05
        m = lgb.LGBMRegressor(**p).fit(a, np.log(y)); return np.exp(m.predict(b))
    return f
MODELS.update({'lgbd_log1m': lgbd('log1m'), 'lgbd_log': lgbd('log')})

def lgbd_t(tf='penn', **kw):
    """tf: 'penn' -> log(n^2-1+eps) (Penn: n^2-1 ~ (wp/Eg)^2), L1 in transformed space (median-equivariant)."""
    import lightgbm as lgb
    fw = {'penn': (lambda y: np.log(y ** 2 - 1 + 0.1), lambda t: np.sqrt(np.exp(t) + 1 - 0.1)),
          'log': (np.log, np.exp)}[tf]
    def f(A, y, B):
        a, b, _ = clean(A, B)
        p = dict(n_estimators=3000, learning_rate=0.015, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.3, reg_lambda=1.0, objective='l1', n_jobs=1, verbose=-1, random_state=0); p.update(kw)
        m = lgb.LGBMRegressor(**p).fit(a, fw[0](y)); return fw[1](m.predict(b))
    return f
MODELS.update({'lgbd_penn': lgbd_t('penn'), 'lgbd_log_l63': lgbd_t('log', num_leaves=63, min_child_samples=5),
               'lgbd_log_cs15': lgbd_t('log', colsample_bytree=0.15), 'lgbd_log_huber': lgbd_t('log', objective='huber', alpha=0.1)})
MODELS.update({'lgbd_penn_l63': lgbd_t('penn', num_leaves=63, min_child_samples=5),
               'lgbd_penn_l127': lgbd_t('penn', num_leaves=127, min_child_samples=3, colsample_bytree=0.2),
               'lgbd_penn_d': lgbd_t('penn', num_leaves=63, min_child_samples=5, learning_rate=0.03, n_estimators=3000, colsample_bytree=0.2, reg_lambda=0.0)})

def nomd(fn):  # drop MACE-descriptor columns
    def f(A, y, B):
        c = [x for x in A.columns if not x.startswith('md')]; return fn(A[c], y, B[c])
    return f
def mdonly(fn):  # MACE descriptors + MLIP phonon feats only
    def f(A, y, B):
        c = [x for x in A.columns if x.startswith('md') or x.startswith('mlip')]; return fn(A[c], y, B[c])
    return f
MODELS.update({'qr_tdos_nomd': nomd(qet_ratio('mlip_lastpeak_tdos')), 'qr_wp99_nomd': nomd(qet_ratio('mlip_wp99')),
               'qr_wmax_nomd': nomd(qet_ratio('mlip_wmax')), 'qet_log_nomd': nomd(qet('log')),
               'lgbd_huber_md': lgbd_t('log', objective='huber', alpha=0.1), 'lgbd_huber_mdonly': mdonly(lgbd_t('log', objective='huber', alpha=0.1))})
def catd(**kw):
    from catboost import CatBoostRegressor
    def f(A, y, B):
        a, b, _ = clean(A, B)
        p = dict(iterations=3000, learning_rate=0.04, depth=7, loss_function='MAE', thread_count=1, verbose=0, random_seed=0, rsm=0.2); p.update(kw)
        return np.exp(CatBoostRegressor(**p).fit(a, np.log(y)).predict(b))
    return f
MODELS.update({'catd_log': catd()})
