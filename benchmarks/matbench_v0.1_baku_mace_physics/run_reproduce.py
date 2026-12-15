"""Portable 5-fold reproduction entry point for Baku-MACE-Physics-QRF (matbench_phonons & matbench_jdft2d)."""
import gzip
import json
import os
import sys
from pathlib import Path
from matbench.bench import MatbenchBenchmark

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CRYS_MD", "0")


def run_task(task_name: str):
    mb = MatbenchBenchmark(subset=[task_name], autoload=False)
    if task_name == "matbench_phonons":
        import crys_phonons_v1 as mod
        fn = mod.fit_predict
    elif task_name == "matbench_jdft2d":
        import opus_jdft_v5 as mod
        fn = mod.fit_predict
    else:
        raise ValueError(task_name)
    for task in mb.tasks:
        task.load()
        for fold in task.folds:
            tr_x, tr_y = task.get_train_and_val_data(fold)
            te_x = task.get_test_data(fold, include_target=False)
            task.record(fold, fn(task.dataset_name, fold, tr_x, tr_y, te_x))
    return mb


if __name__ == "__main__":
    print("Run `python run_reproduce.py` after placing local MACE-MP-0 cache (see README.md).")
