"""Step 2: frozen foundation-MLIP (MACE-MP-0) descriptors for a matbench task, pooled per structure."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
torch.set_num_threads(3)
from matbench.bench import MatbenchBenchmark
from pymatgen.io.ase import AseAtomsAdaptor
from mace.calculators import mace_mp

TASK = sys.argv[1] if len(sys.argv) > 1 else "matbench_jdft2d"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "medium"
OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
mb = MatbenchBenchmark(autoload=False, subset=[TASK]); task = list(mb.tasks)[0]; task.load()
df = task.df
calc = mace_mp(model=MODEL, device="cuda" if torch.cuda.is_available() else "cpu", default_dtype="float64")
rows, idx = [], []
for i, (key, s) in enumerate(df["structure"].items()):
    atoms = AseAtomsAdaptor.get_atoms(s)
    D = calc.get_descriptors(atoms, invariants_only=True)  # (n_atoms, dim)
    D = np.asarray(D, dtype=np.float64)
    e = calc.get_potential_energy(atoms) / len(atoms) if False else np.nan
    feats = np.concatenate([D.mean(0), D.std(0), D.min(0), D.max(0)])
    rows.append(feats); idx.append(key)
    if i % 100 == 0:
        print(i, D.shape, round(time.time() - t0, 1), "s", flush=True)
X = pd.DataFrame(np.vstack(rows), index=idx)
X.columns = [f"mace_{c}" for c in X.columns]
X.to_parquet(os.path.join(OUT, f"{TASK}_mace_{MODEL}.parquet"))
print("done", X.shape, round(time.time() - t0, 1), "s", "peak GPU MB", round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0)
