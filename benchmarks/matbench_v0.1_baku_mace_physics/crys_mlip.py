"""Label-free physics featurizer: harmonic phonons from a pretrained universal interatomic potential (MACE-MP,
trained on MPtrj energies/forces only -- no phonon labels) via phonopy finite displacements.
Emits omega_max, last-PHDOS-peak proxy, DOS moments etc. per structure. Cache: data/crys_<task>_mlip.pkl
usage: crys_mlip.py task [shard nshard]"""
import sys, os, pickle, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = '/home/ubuntu/baku_matbench'
sys.path.append(f'{ROOT}/data/crys_pylib')   # appended: venv packages take precedence
sys.path.insert(0, f'{ROOT}/runs')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import torch; torch.set_num_threads(1)
from crys_feats import skey
THZ2CM = 33.35641

_calc = None
def calc():
    global _calc
    if _calc is None:
        from mace.calculators import mace_mp
        _calc = mace_mp(model=os.environ.get('CRYS_MACE', 'medium'), default_dtype=os.environ.get('CRYS_DT','float32'), device='cpu')
    return _calc

def supercell_matrix(s, min_len=7.0, max_atoms=80):
    abc = np.array(s.lattice.abc); mult = np.maximum(1, np.ceil(min_len / abc)).astype(int)
    while len(s) * mult.prod() > max_atoms and mult.max() > 1:
        mult[np.argmax(mult)] -= 1
    return np.diag(mult)

def last_peak(freqs, dos):
    """highest-frequency local maximum of a DOS curve (ignoring tiny wiggles)."""
    thr = 0.05 * dos.max()
    for i in range(len(dos) - 2, 0, -1):
        if dos[i] >= dos[i - 1] and dos[i] >= dos[i + 1] and dos[i] > thr:
            return freqs[i]
    return freqs[np.argmax(dos)]

def phonon_feats(s):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from ase import Atoms
    c = calc()
    u = PhonopyAtoms(symbols=[sp.symbol for sp in s.species], cell=s.lattice.matrix, scaled_positions=s.frac_coords)
    ph = Phonopy(u, supercell_matrix=supercell_matrix(s), primitive_matrix=None)
    ph.generate_displacements(distance=0.01)
    sc = ph.supercell
    def forces(pa):
        a = Atoms(symbols=pa.symbols, cell=pa.cell, scaled_positions=pa.scaled_positions, pbc=True)
        a.calc = c; return a.get_forces()
    f0 = forces(sc)
    F = [forces(d) - f0 for d in ph.supercells_with_displacements]
    ph.forces = np.array(F)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    out = {'mlip_ndisp': len(F), 'mlip_resid_f': float(np.abs(f0).max())}
    ph.run_mesh([12, 12, 12] if len(s) < 20 else [8, 8, 8], with_eigenvectors=False)
    fr = ph.get_mesh_dict()['frequencies'].ravel() * THZ2CM
    out['mlip_wmax'] = fr.max(); out['mlip_wmin'] = fr.min()
    out['mlip_wp99'] = np.percentile(fr, 99); out['mlip_wp95'] = np.percentile(fr, 95); out['mlip_wmean'] = fr[fr > 0].mean()
    out['mlip_w2rms'] = np.sqrt(np.mean(fr ** 2))
    ph.run_qpoints([[0, 0, 0]]); g = ph.get_qpoints_dict()['frequencies'].ravel() * THZ2CM
    out['mlip_wgamma_max'] = g.max(); out['mlip_wgamma_min3'] = np.sort(g)[:3].min()
    for sig in [5.0, 10.0, 20.0]:
        grid = np.arange(min(0, fr.min()) - 50, fr.max() + 60, 1.0)
        dos = np.exp(-0.5 * ((grid[:, None] - fr[None, :]) / sig) ** 2).sum(1)
        out[f'mlip_lastpeak_s{int(sig)}'] = last_peak(grid, dos)
    # phonopy total DOS (default smearing / tetrahedron)
    try:
        ph.run_total_dos(freq_pitch=0.05)
        d = ph.get_total_dos_dict(); out['mlip_lastpeak_tdos'] = last_peak(d['frequency_points'] * THZ2CM, d['total_dos'])
    except Exception:
        out['mlip_lastpeak_tdos'] = np.nan
    return out

if __name__ == '__main__':
    task = sys.argv[1]; shard = int(sys.argv[2]) if len(sys.argv) > 2 else 0; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    df = pd.read_pickle(f'{ROOT}/data/crys/{task}.pkl')
    cache = f'{ROOT}/data/crys_{task}_mlip_{shard}of{ns}.pkl'
    C = pickle.load(open(cache, 'rb')) if os.path.exists(cache) else {}
    t0 = time.time(); done = 0
    for i, s in enumerate(df.structure):
        if i % ns != shard: continue
        k = skey(s)
        if k in C: continue
        try:
            C[k] = phonon_feats(s)
        except Exception as e:
            print('fail', i, repr(e)[:200], flush=True); C[k] = {}
        done += 1
        if done % 20 == 0:
            pickle.dump(C, open(cache, 'wb')); print(i, len(C), f'{time.time()-t0:.0f}s', C[k], flush=True)
    pickle.dump(C, open(cache, 'wb')); print('DONE', len(C), time.time() - t0)
