"""matbench_jdft2d v2: geometry+Magpie+Hamaker-sheet vdW features -> ExtraTrees quantile forest whose splits are
grown on sqrt(E_exf) (variance-stabilised), prediction = forest-weighted median of raw E_exf (MAE-optimal).
Chosen by inner CV on outer-train folds only (QET_vdw_sqrty: 28.328 vs 28.885 raw-y). No test labels used."""
import sys, numpy as np, pandas as pd, warnings
sys.path.insert(0, '/home/ubuntu/baku_matbench/runs'); warnings.filterwarnings('ignore')
import opus_jdft_feats as F1, opus_jdft_vdw as F2
from opus_qrf import QuantileForest
def feats(x): return pd.concat([F1.featurize(x), F2.featurize(x)], axis=1).fillna(-1).values
def fit_predict(task_name, fold, train_inputs, train_outputs, test_inputs):
    A = feats(train_inputs); B = feats(test_inputs); y = np.asarray(train_outputs, float)
    m = QuantileForest('et', n_estimators=2000, random_state=0, max_features=0.5).fit(A, np.sqrt(y))
    W = m.weights(B); o = np.argsort(y); cw = np.cumsum(W[:, o], 1)
    return y[o][np.minimum((cw < 0.5).sum(1), len(y) - 1)]
