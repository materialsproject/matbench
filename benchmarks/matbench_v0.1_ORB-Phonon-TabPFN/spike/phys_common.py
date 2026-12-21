"""Shared helpers for phys_phonons.py / phys_elastic.py (ORB-v3 conservative-inf-omat physics features).

Hard limits: one process, 3 threads, resident memory < 3.5 GB (clean abort), no multiprocessing.
Import this module BEFORE torch/numpy-heavy imports in the caller (it sets thread env vars).
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"
os.environ.setdefault("PYTHONUTF8", "1")
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, psutil

RSS_LIMIT = 3.5 * 2**30
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CHUNK = 50
_proc = psutil.Process()
peak_rss = 0


class MemoryAbort(RuntimeError):
    pass


def rss_check():
    """Raise MemoryAbort when resident memory > 3.5 GB. Also tracks the peak."""
    global peak_rss
    r = _proc.memory_info().rss
    peak_rss = max(peak_rss, r)
    if r > RSS_LIMIT:
        raise MemoryAbort(f"RSS {r / 2**30:.2f} GB > 3.5 GB")
    return r


def init_torch():
    import torch
    torch.set_num_threads(3)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    # no TF32 anywhere
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def load_task(task_name):
    from matbench.bench import MatbenchBenchmark
    mb = MatbenchBenchmark(autoload=False, subset=[task_name])
    task = list(mb.tasks)[0]
    task.load()
    return task


def make_calc():
    """ORB-v3 conservative-inf-omat, float32-highest, persistent calculator on cuda.

    Deviation from the default setup: the default edge method (knn_alchemi, warp CUDA kernels) fails to build on this
    machine (no nvcc), so graphs are built on CPU with knn_scipy (deterministic, same as the embedding scripts) and
    moved to the GPU; compile=False as in the embedding scripts.
    """
    from ase.calculators.calculator import Calculator, all_changes
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    class CpuGraphORB(ORBCalculator):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            Calculator.calculate(self, atoms)
            batch = self.adapter.from_ase_atoms(atoms=atoms, max_num_neighbors=self.max_num_neighbors,
                                                edge_method="knn_scipy", half_supercell=self.half_supercell,
                                                device="cpu")
            out = self.model.predict(batch.to(self.device))
            self._update_results(out)

    model, adapter = pretrained.orb_v3_conservative_inf_omat(
        device="cuda", precision="float32-highest", compile=False)
    model.eval()
    return CpuGraphORB(model, atoms_adapter=adapter, device="cuda")


def to_atoms(struct):
    from pymatgen.io.ase import AseAtomsAdaptor
    if not struct.is_ordered:
        raise ValueError("disordered structure (partial occupancies)")
    atoms = AseAtomsAdaptor.get_atoms(struct)
    atoms.set_constraint()          # strip any accidental constraints
    atoms.pbc = True
    return atoms


def select_ids(task, limit=None, start=None, stop=None):
    ids = list(task.df.index)
    ids = ids[(start or 0):(stop if stop is not None else len(ids))]
    if limit is not None:
        ids = ids[:limit]
    return ids


def _write(df, path):
    tmp = path + ".tmp"
    df.to_parquet(tmp)
    os.replace(tmp, path)


def run_chunked(task, ids, out_path, fn, calc, label):
    """Process ids not yet in out_path; write partial results every CHUNK structures. Resume-safe."""
    done = pd.DataFrame()
    if os.path.exists(out_path):
        done = pd.read_parquet(out_path)
    todo = [i for i in ids if i not in done.index]
    print(f"[{label}] {len(ids)} selected, {len(done)} already in file, {len(todo)} to do", flush=True)
    rows, keys, aborted = [], [], False
    t_start = time.time()

    def flush():
        nonlocal done, rows, keys
        if rows:
            new = pd.DataFrame(rows, index=pd.Index(keys, name=done.index.name or "mbid"))
            done = new if done.empty else pd.concat([done, new])
            _write(done, out_path)
            rows, keys = [], []

    for n, key in enumerate(todo):
        t0 = time.time()
        try:
            rss_check()
            row = fn(task.df.loc[key, "structure"], calc)
            row.setdefault("status", "ok")
        except MemoryAbort as e:
            print(f"[{label}] MEMORY ABORT at {key}: {e}", flush=True)
            aborted = True
            break
        except Exception as e:  # noqa: BLE001 - per-structure failure is data, not a crash
            row = {"status": f"fail:{type(e).__name__}:{str(e)[:80]}"}
        row["time_s"] = time.time() - t0
        row["peak_rss_gb"] = peak_rss / 2**30
        rows.append(row); keys.append(key)
        if (n + 1) % CHUNK == 0:
            flush()
            el = time.time() - t_start
            print(f"[{label}] {n + 1}/{len(todo)}  {el / (n + 1):.2f} s/struct  rss {peak_rss / 2**30:.2f} GB", flush=True)
    flush()
    return done.loc[[i for i in ids if i in done.index]], aborted, time.time() - t_start


def summary(label, df, aborted, elapsed, n_new_hint=None):
    import torch
    t = df["time_s"].dropna()
    gpu = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0
    nfail = int(df["status"].astype(str).str.startswith("fail").sum())
    print(f"[{label}] rows={len(df)} fail={nfail} mean_time={t.mean():.2f}s median={t.median():.2f}s "
          f"p90={t.quantile(.9):.2f}s total={elapsed:.1f}s peak_rss={peak_rss / 2**30:.2f}GB "
          f"(OS peak_wset {_proc.memory_info().peak_wset / 2**30:.2f}GB) peak_gpu={gpu:.0f}MB aborted={aborted}", flush=True)
    return nfail
