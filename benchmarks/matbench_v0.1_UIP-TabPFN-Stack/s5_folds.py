"""Step 5a: write the per-fold inputs of the stacking pipeline (s5_stack.py): for each official outer fold,
folds/fold{k}/train.parquet (all feature blocks + target) and folds/fold{k}/test_X.parquet (features only).
Feature blocks: matminer (s1), MACE-MP-0 medium and MACE medium-mpa-0 (s2), ORB-v3 (s2_orb), raw and unreduced;
the stacking pipeline does its own per-fold scaling and PCA."""
import os
import pandas as pd
from matbench.bench import MatbenchBenchmark

T = "matbench_jdft2d"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
DST = "folds"
mb = MatbenchBenchmark(autoload=False, subset=[T]); task = list(mb.tasks)[0]; task.load()
blocks = {"mm": f"{T}_matminer.parquet", "mace_medium": f"{T}_mace_medium.parquet",
          "mace_mpa": f"{T}_mace_medium-mpa-0.parquet", "orb": f"{T}_orb.parquet"}
X = pd.concat([pd.read_parquet(os.path.join(OUT, f)).add_prefix(k + "__") for k, f in blocks.items()], axis=1)
for f in task.folds:
    tr, ytr = task.get_train_and_val_data(f); te = task.get_test_data(f, include_target=False)
    d = os.path.join(DST, f"fold{f}"); os.makedirs(d, exist_ok=True)
    A = X.loc[tr.index].copy(); A.index.name = "id"; A["target"] = ytr.values
    B = X.loc[te.index].copy(); B.index.name = "id"
    A.to_parquet(os.path.join(d, "train.parquet")); B.to_parquet(os.path.join(d, "test_X.parquet"))
print("wrote", X.shape)
