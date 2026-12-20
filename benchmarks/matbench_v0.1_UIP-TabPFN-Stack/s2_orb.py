"""Frozen ORB-v3 node features pooled per structure. Usage: s2_orb.py TASK [orb_v3_direct_20_mpa]"""
import os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "3"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
torch.set_num_threads(3)
from matbench.bench import MatbenchBenchmark
from pymatgen.io.ase import AseAtomsAdaptor
from orb_models.forcefield import pretrained

TASK = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 else "orb_v3_direct_20_mpa"
OUT = os.path.join(os.path.dirname(__file__), "out")
t0 = time.time()
mb = MatbenchBenchmark(autoload=False, subset=[TASK]); task = list(mb.tasks)[0]; task.load()
model, adapter = getattr(pretrained, NAME)(device="cuda", precision="float32-high", compile=False)
model.eval()
rows, idx = [], []
with torch.no_grad():
    for i, (key, s) in enumerate(task.df["structure"].items()):
        g = adapter.from_ase_atoms(AseAtomsAdaptor.get_atoms(s), device="cpu", edge_method="knn_scipy").to("cuda")
        out = model(g)
        D = out["node_features"].double().cpu().numpy()
        e = out.get("energy")
        e = float(e.reshape(-1)[0].cpu()) / len(s) if e is not None else np.nan
        rows.append(np.concatenate([D.mean(0), D.std(0), D.min(0), D.max(0), [e]])); idx.append(key)
        if i % 200 == 0: print(i, D.shape, round(time.time() - t0, 1), "s", flush=True)
X = pd.DataFrame(np.vstack(rows), index=idx); X.columns = [f"orb_{c}" for c in X.columns]
X.to_parquet(os.path.join(OUT, f"{TASK}_orb.parquet"))
print("done", X.shape, round(time.time() - t0, 1), "s peak GPU MB", round(torch.cuda.max_memory_allocated() / 2**20))
