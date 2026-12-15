"""matbench_jdft2d v5 (PRE-REGISTERED, frozen before any official run): v4 (geometry + Magpie + Hamaker-sheet vdW; ET quantile forest
grown on sqrt(E_exf), min_samples_leaf=2, weighted median under W^1.3) + 4 MACE-MP-0 re-stacking binding features
(E_mono - E_restacked; the pretrained MPtrj potential has no exfoliation labels). Inner CV only (10-fold, n~458) vs v4 config:
seed 777 -1.30+-0.52, seed 888 -0.93+-0.37 (subset picked on these), fresh confirmation seed 999 -0.96+-0.59."""
import sys, numpy as np, warnings
sys.path.insert(0, '/home/ubuntu/baku_matbench/runs'); warnings.filterwarnings('ignore')
from opus_jdft_v2 import feats
import opus_jdft_mace_sub as MS
from opus_qrf import QuantileForest
P = 1.3
def X(inputs): return np.hstack([feats(inputs), MS.featurize(inputs).fillna(-1).values])
def fit_predict(task_name, fold, train_inputs, train_outputs, test_inputs):
    A = X(train_inputs); B = X(test_inputs); y = np.asarray(train_outputs, float)
    W = QuantileForest('et', n_estimators=2000, random_state=0, max_features=0.5, min_samples_leaf=2).fit(A, np.sqrt(y)).weights(B) ** P
    W = W / W.sum(1, keepdims=True); o = np.argsort(y); cw = np.cumsum(W[:, o], 1)
    return y[o][np.minimum((cw < 0.5).sum(1), len(y) - 1)]
