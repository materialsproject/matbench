"""Step 6: final prediction = 0.5 * (mean of the 4 seed runs of s4_nested.py) + 0.5 * (s5_stack.py), per test
sample; weights fixed in advance (PROTOCOL.md, Addendum 4). Records the result with the matbench API.

    python s6_blend.py pred_seed0.json pred_seed1.json pred_seed2.json pred_seed3.json pred_stack
"""
import gzip, json, os, shutil, sys
import numpy as np, pandas as pd
from matbench.bench import MatbenchBenchmark

seeds = [json.load(open(p)) for p in sys.argv[1:5]]
stack_dir = sys.argv[5]
mb = MatbenchBenchmark(autoload=False, subset=["matbench_jdft2d"])
for task in mb.tasks:
    task.load()
    for f in task.folds:
        te = task.get_test_data(f, include_target=False)
        st = pd.read_csv(os.path.join(stack_dir, f"fold{f}.csv")).set_index("id")["pred"]
        ens = np.mean([[s[str(f)][k] for k in te.index] for s in seeds], axis=0)
        task.record(f, 0.5 * ens + 0.5 * st.loc[te.index].to_numpy())
mb.to_file("results.json.gz")
raw = open("results.json.gz", "rb").read()
if raw[:2] != b"\x1f\x8b":  # make sure the file is real gzip
    with gzip.open("results.json.gz", "wb") as g:
        g.write(raw)
print(mb.scores)
