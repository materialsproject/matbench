"""Lean subset of MACE re-stacking binding features (drops absolute energy and redundant columns)."""
import opus_jdft_mace as M
COLS = ['mc_bind_max', 'mc_bind_d35', 'mc_bind_d42', 'mc_dopt']
def featurize(structs, save=False): return M.featurize(structs, save=False)[COLS]
