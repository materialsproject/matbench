"""Portable 5-fold Matbench reproduction driver for matbench_v0.1_baku_hurdle_gap."""
import gzip
import os
import sys
from pathlib import Path
from matbench.bench import MatbenchBenchmark

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fx_feats
import fx_model_gap_v2

# Point cache & log paths to local working directory without modifying frozen source files
fx_feats.ROOT = str(HERE)
fx_feats.CACHE = str(HERE / "fx_feat_cache.pkl")
(HERE / "logs").mkdir(exist_ok=True)


def main():
    out_path = HERE / "reproduced_results.json.gz"
    mb = MatbenchBenchmark(subset=["matbench_expt_gap"], autoload=False)
    for task in mb.tasks:
        task.load()
        for fold in task.folds:
            train_inputs, train_outputs = task.get_train_and_val_data(fold)
            test_inputs = task.get_test_data(fold, include_target=False)
            preds = fx_model_gap_v2.fit_predict(
                task.dataset_name, fold, train_inputs, train_outputs, test_inputs, tag="gap_v2_repro"
            )
            task.record(fold, preds)
    raw_tmp = HERE / "_raw_results.json"
    mb.to_file(str(raw_tmp))
    raw_bytes = raw_tmp.read_bytes()
    payload = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    with gzip.open(out_path, "wb") as f:
        f.write(payload)
    raw_tmp.unlink(missing_ok=True)
    print(f"Wrote gzipped results to {out_path}; MAE = {mb.matbench_expt_gap.scores.mae.mean:.6f} eV")


if __name__ == "__main__":
    main()
