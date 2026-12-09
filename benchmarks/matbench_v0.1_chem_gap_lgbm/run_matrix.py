"""Frozen four-cell LightGBM comparison on the official experimental-gap folds."""
import gzip
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from matbench.bench import MatbenchBenchmark
from matminer.featurizers.composition import (
    AtomicOrbitals, BandCenter, ElementFraction, ElementProperty, IonProperty,
    Meredig, Stoichiometry, ValenceOrbital,
)
from pymatgen.core import Composition
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

TASK = "matbench_expt_gap"
TARGET = "gap expt"
CELLS = [(features, mode) for features in ("base", "rich") for mode in ("direct", "hurdle")]
GRID = [(leaves, rounds) for leaves in (15, 31) for rounds in (300, 700)]
MAG = ElementProperty.from_preset("magpie")
FRAC = ElementFraction()
MER = Meredig()
AO = AtomicOrbitals()
EXTRA = [Stoichiometry(), ValenceOrbital(), IonProperty(fast=True), BandCenter(), AO, MER]


def selected_columns(block):
    labels = block.feature_labels()
    if block is AO:
        return [labels.index(name) for name in ("HOMO_energy", "LUMO_energy", "gap_AO")]
    if block is MER:
        return [labels.index(name) for name in ("range AtomicRadius", "mean AtomicRadius")]
    return list(range(len(labels)))


@lru_cache(maxsize=None)
def features(formula):
    comp = Composition(formula)
    base = list(MAG.featurize(comp)) + list(FRAC.featurize(comp))
    rich = []
    for block in EXTRA:
        indices = selected_columns(block)
        try:
            values = block.featurize(comp)
        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
            rich.extend([np.nan] * len(indices))
        else:
            rich.extend(values[i] for i in indices)
    return base + rich


def matrix(frame):
    values = np.array([features(str(comp)) for comp in frame["composition"]], dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def predict(mode, x, y, test, leaves, rounds, device):
    params = dict(num_leaves=leaves, n_estimators=rounds, learning_rate=0.05,
                  n_jobs=4, verbosity=-1, random_state=42, device_type=device)
    positive = y > 0
    reg = lgb.LGBMRegressor(objective="regression", **params)
    if mode == "direct":
        reg.fit(x, y)
        return np.maximum(reg.predict(test), 0), None
    clf = lgb.LGBMClassifier(**params).fit(x, positive)
    reg.fit(x[positive], y[positive])
    probability = clf.predict_proba(test)[:, 1]
    return probability * np.maximum(reg.predict(test), 0), probability


def choose_device():
    # The wheel's actual CUDA build is tested on synthetic values before any score.
    v = np.arange(128, dtype=float).reshape(-1, 1)
    try:
        lgb.LGBMRegressor(n_estimators=1, device_type="cuda", verbosity=-1).fit(v, v.ravel())
        return "cuda"
    except lgb.basic.LightGBMError as exc:
        print("CUDA probe:", str(exc), flush=True)
        return "cpu"


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    print("LightGBM", lgb.__version__, "device", device, flush=True)
    benches = {cell: MatbenchBenchmark(autoload=False, subset=[TASK]) for cell in CELLS}
    task = next(iter(benches.values())).matbench_expt_gap
    task.load()
    base_size = len(MAG.feature_labels()) + len(FRAC.feature_labels())
    assert base_size == 250
    records = {cell: [] for cell in CELLS}
    selections = {cell: [] for cell in CELLS}
    for fold in task.folds:
        train = task.get_train_and_val_data(fold, as_type="df")
        test = task.get_test_data(fold, include_target=False, as_type="df")
        assert train.index.intersection(test.index).empty
        x, x_test = matrix(train), matrix(test)
        y = train[TARGET].to_numpy()
        fit, valid = train_test_split(np.arange(len(y)), test_size=0.2,
                                      random_state=42 + int(fold), stratify=y > 0)
        print("fold", fold, "features", x.shape[1], flush=True)
        for cell in CELLS:
            feature_set, mode = cell
            end = base_size if feature_set == "base" else x.shape[1]
            data = x[:, :end]
            trials = []
            for leaves, rounds in GRID:
                pv, _ = predict(mode, data[fit], y[fit], data[valid], leaves, rounds, device)
                trials.append((float(mean_absolute_error(y[valid], pv)), leaves, rounds))
            score, leaves, rounds = min(trials)
            pred, prob = predict(mode, data, y, x_test[:, :end], leaves, rounds, device)
            assert np.isfinite(pred).all()
            config = dict(features=feature_set, mode=mode, num_leaves=leaves,
                          n_estimators=rounds, inner_mae=score, device=device)
            rec = pd.DataFrame(dict(sample_id=test.index, fold=int(fold), prediction_eV=pred))
            if prob is not None:
                rec["prob_positive"] = prob
            records[cell].append(rec)
            selections[cell].append(dict(fold=int(fold), trials=trials, **config))
            print(f"fold {fold} {cell}: inner {score:.5f}", flush=True)

    # Read held-out labels for diagnostics only after all predictions are fixed.
    truth = pd.concat([task.get_test_data(k, include_target=True, as_type="df")[TARGET]
                       for k in task.folds])
    assert truth.index.is_unique and len(truth) == 4604
    for cell in CELLS:
        folder = out / "_".join(cell)
        folder.mkdir(exist_ok=True)
        df = pd.concat(records[cell], ignore_index=True)
        df["target_eV"] = df.sample_id.map(truth)
        assert df.sample_id.is_unique and set(df.sample_id) == set(truth.index)
        assert df.target_eV.notna().all()
        result_task = benches[cell].matbench_expt_gap
        if result_task is not task:
            result_task.load()
        for rec, config in zip(records[cell], selections[cell]):
            fold = config["fold"]
            expected = result_task.get_test_data(fold, include_target=False, as_type="df").index
            assert list(rec.sample_id) == list(expected)
            result_task.record(fold, rec.prediction_eV.tolist(),
                               params={k: v for k, v in config.items() if k != "trials"})
        df.to_csv(folder / "predictions.csv", index=False)
        result_file = folder / "results.json.gz"
        benches[cell].to_file(str(result_file))
        if result_file.read_bytes()[:2] != b"\x1f\x8b":
            uncompressed = result_file.read_bytes()
            with gzip.open(result_file, "wb") as stream:
                stream.write(uncompressed)
        (folder / "selection.json").write_text(json.dumps(selections[cell], indent=2))
    print("Completed all four cells", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    main(Path(sys.argv[1]))
