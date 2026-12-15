"""matbench_phonons v1: hand vibrational-physics feats (844) + MACE-MP-0 phonopy phonon feats (label-free, pretrained on
MPtrj energies/forces only) -> ExtraTrees quantile forest, splits grown on log(y), prediction = forest-weighted median of
raw y (MAE-optimal). Config chosen by inner 5-fold CV on outer-train folds only (inner MAE 21.45 vs 29.52 w/o MLIP)."""
import os, sys, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/ubuntu/baku_matbench/runs')
os.environ['CRYS_MD'] = '0'   # v1 excludes MACE descriptor embeddings
import crys_feats, crys_models as M
def fit_predict(task_name, fold, train_inputs, train_outputs, test_inputs):
    A = crys_feats.get(task_name, list(train_inputs)); B = crys_feats.get(task_name, list(test_inputs))
    A = A[[c for c in A.columns if not c.startswith('md')]]; B = B[A.columns]
    return M.qet('log', mf=0.3, n=2000)(A, np.asarray(train_outputs, float), B)
