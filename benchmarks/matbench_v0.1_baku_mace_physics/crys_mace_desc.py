"""Label-free pretrained representation: MACE-MP-0 invariant per-atom descriptors (single forward pass, no labels),
pooled by mean/max/min/std (+ mass-weighted mean). Cache: data/crys_<task>_macedesc.pkl {skey: float32 vec}
usage: crys_mace_desc.py task"""
import sys, os, pickle, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = '/home/ubuntu/baku_matbench'
sys.path.append(f'{ROOT}/data/crys_pylib'); sys.path.insert(0, f'{ROOT}/runs')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import torch; torch.set_num_threads(1)
from crys_feats import skey

def pooled(calc, s):
    from ase import Atoms
    a = Atoms(symbols=[sp.symbol for sp in s.species], cell=s.lattice.matrix, scaled_positions=s.frac_coords, pbc=True)
    D = np.asarray(calc.get_descriptors(a, invariants_only=True))  # (n_atoms, d)
    m = np.array([sp.atomic_mass for sp in s.species], float); w = m / m.sum()
    return np.concatenate([D.mean(0), D.max(0), D.min(0), D.std(0), w @ D]).astype(np.float32)

def load(task, structures):
    C = pickle.load(open(f'{ROOT}/data/crys_{task}_macedesc.pkl', 'rb'))
    X = np.vstack([C[skey(s)] for s in structures])
    return pd.DataFrame(X, columns=[f'md{i}' for i in range(X.shape[1])])

if __name__ == '__main__':
    task = sys.argv[1]
    from mace.calculators import mace_mp
    calc = mace_mp(model='medium', default_dtype='float32', device='cpu')
    df = pd.read_pickle(f'{ROOT}/data/crys/{task}.pkl')
    cache = f'{ROOT}/data/crys_{task}_macedesc.pkl'
    C = pickle.load(open(cache, 'rb')) if os.path.exists(cache) else {}
    t0 = time.time()
    for i, s in enumerate(df.structure):
        k = skey(s)
        if k in C: continue
        with torch.no_grad() if False else torch.enable_grad():
            C[k] = pooled(calc, s)
        if i % 200 == 0:
            pickle.dump(C, open(cache, 'wb')); print(i, len(C), C[k].shape, f'{time.time()-t0:.0f}s', flush=True)
    pickle.dump(C, open(cache, 'wb')); print('DONE', len(C), time.time() - t0)
