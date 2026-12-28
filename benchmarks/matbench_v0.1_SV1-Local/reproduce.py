"""Rebuild SV1-Local directly on the official Matbench Phonons task.

    python reproduce.py --out replay
    python reproduce.py --fit --device cuda --out retrained

Use a new output folder. Reproduction never needs a cached prediction or a phonon
calculation for the benchmark materials. Setting --fit also retrains all five heads.
"""

import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from matbench import MatbenchBenchmark
from local_readout import archive, fit, forecast, load
from response import SV1

ROOT = Path(__file__).resolve().parent
TASK = "matbench_phonons"


def geometry(s):
    return (
        list(map(int, s.atomic_numbers)),
        s.lattice.matrix.tolist(),
        s.frac_coords.tolist(),
    )


def run(out, device="cpu", retrain=False):
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    backbone = SV1(device)
    mb = MatbenchBenchmark(subset=[TASK], autoload=False)
    (task,) = mb.tasks
    task.load()
    seen = set()
    predictions = []
    # Cache only single-structure, fixed-backbone descriptors. No labels, transforms or fits.
    cache = {}

    def transform(X):
        batch = []
        for key, s in X.items():
            if key not in cache:
                cache[key] = backbone.features(geometry(s))
                if len(cache) % 50 == 0:
                    print(
                        "Materials",
                        len(cache),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            batch.append(cache[key])
        return batch

    for fold in task.folds:
        test = task.get_test_data(fold, include_target=False)
        assert len(test) == 253 and not seen.intersection(test.index)
        seen.update(test.index)
        if retrain:
            X, y = task.get_train_and_val_data(fold)
            assert (
                len(X) == 1012
                and X.index.equals(y.index)
                and set(X.index).isdisjoint(test.index)
            )
            model, info = fit(transform(X), y.to_numpy())
            archive(model, out / f"local_{fold}.npz")
            model = load(out / f"local_{fold}.npz", device)
            (out / f"selection_{fold}.json").write_text(json.dumps(info, indent=2))
        else:
            model = load(ROOT / f"local_{fold}.npz", device)
        pred = forecast(model, transform(test))
        assert pred.shape == (253,) and np.isfinite(pred).all()
        predictions.append((int(fold), list(test.index), pred.tolist()))
        del model
    assert len(seen) == 1265 and len(predictions) == 5
    (out / "predictions.json").write_text(json.dumps(predictions, allow_nan=False))
    # Complete and save every prediction before the first record call.
    for fold, keys, pred in predictions:
        task.record(fold, pred, params=dict(method="SV1-Local", seed=17, fold=fold))
    assert mb.is_valid and task.all_folds_recorded
    mb.to_file(str(out / "results.json.gz"))
    print(
        "MAE",
        task.scores["mae"],
        "elapsed_s",
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.out, a.device, a.fit)
