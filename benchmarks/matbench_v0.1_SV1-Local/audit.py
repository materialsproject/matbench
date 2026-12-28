"""Verify the public bundle, overlap and the official split. This program does not fit a model."""

from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys
import numpy as np
from matbench import MatbenchBenchmark

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_bytes())


def external(filename):
    with gzip.open(BASE / filename, mode="rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def system(elems):
    return "-".join(sorted(set(elems)))


def audit(result=None):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    hashes = read("manifest.json")
    for name, digest in hashes.items():
        f = BASE / name
        assert (
            f.name == name and hashlib.sha256(f.read_bytes()).hexdigest() == digest
        ), name
        if f.suffix == ".npz":
            with np.load(f, allow_pickle=False) as z:
                assert all(np.isfinite(z[k]).all() for k in z.files)
    history = read("pretraining.json")
    assert hashes["sv1_weights.npz"] == history["numeric_state_sha256"]
    stages = history["stages"]
    assert stages[0]["parent"] is None
    assert all(s["parent"] == t["sha256"] for s, t in zip(stages[1:], stages))
    train, dev = external("external_ids.csv.gz"), external("external_dev.csv.gz")
    ids = {r["mp_id"] for r in train}
    dev_ids = {r["mp_id"] for r in dev}
    assert len(ids) == len(train) == 88816 and len(dev) == len(dev_ids) == 4875
    assert not dev_ids.intersection(ids)
    assert sum(int(r["matpes"]) for r in train) == 85289
    assert sum(int(r["bridge"]) for r in train) == 18832
    training_systems = {system(r["system"].split("-")) for r in train}
    dev_systems = {system(r["system"].split("-")) for r in dev}
    assert len(training_systems) == 34801 and not training_systems.intersection(
        dev_systems
    )

    def check_file(path):
        mb = MatbenchBenchmark.from_file(str(path))
        assert mb.is_valid
        (task,) = mb.tasks
        assert task.dataset_name == "matbench_phonons" and task.all_folds_recorded
        return task

    submitted = check_file(BASE / "results.json.gz")
    reproduced = check_file(Path(result)) if result else None
    (task,) = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False).tasks
    task.load()
    checked = set()
    diffs = []
    for fold in task.folds:
        # Only examine element sets in the inputs, independently of predicting.
        x = task.get_test_data(fold, include_target=False)
        assert len(x) == 253 and not checked.intersection(x.index)
        checked.update(x.index)
        for structure in x:
            s = system(site.specie.symbol for site in structure)
            assert s not in training_systems and s not in dev_systems, s
        name = f"fold_{fold}"
        pred = submitted.results[name]["data"]
        assert set(pred) == set(x.index) and np.isfinite(list(pred.values())).all()
        if reproduced is not None:
            new = reproduced.results[name]["data"]
            assert set(new) == set(pred) and np.isfinite(list(new.values())).all()
            diffs.extend(abs(new[i] - pred[i]) for i in x.index)
    assert len(checked) == 1265
    print(
        "Verified manifest and all 5 official folds. No training/development system overlap."
    )
    if diffs:
        print(
            "Mean / maximum prediction discrepancy:", float(np.mean(diffs)), max(diffs)
        )


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else None)
