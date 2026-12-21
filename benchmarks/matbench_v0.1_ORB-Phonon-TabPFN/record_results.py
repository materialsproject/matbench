"""Final step: record the fold predictions with the official matbench API and write results.json.gz.

    python record_results.py

Reads spike/out/pred_phonons_physrule_fold{0..4}.json (pandas Series JSON keyed by matbench id, written by
spike/phys_phonon_fit.py) and orders each fold exactly like task.get_test_data(fold).
"""
import gzip, os
import pandas as pd
from matbench.bench import MatbenchBenchmark

HERE = os.path.dirname(os.path.abspath(__file__))
mb = MatbenchBenchmark(autoload=False, subset=["matbench_phonons"])
for task in mb.tasks:
    task.load()
    for f in task.folds:
        te = task.get_test_data(f, include_target=False)
        p = pd.read_json(os.path.join(HERE, "spike", "out", f"pred_phonons_physrule_fold{f}.json"),
                         typ="series", convert_axes=False)
        p.index = p.index.astype(str)
        assert set(p.index) == set(te.index), f"fold {f}: id mismatch"
        task.record(f, p.loc[te.index].to_numpy(dtype=float))
out = os.path.join(HERE, "results.json.gz")
mb.to_file(out)
raw = open(out, "rb").read()
if raw[:2] != b"\x1f\x8b":  # make sure the file is real gzip
    with gzip.open(out, "wb") as g:
        g.write(raw)
print(mb.scores)
