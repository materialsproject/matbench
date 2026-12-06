"""Replay TRIADS regression checkpoints and record predictions for official Matbench folds."""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from matbench.bench import MatbenchBenchmark
from pymatgen.core import Composition
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from bandgap_features import BandGapFeaturizer

HERE = Path(__file__).resolve().parent
SOURCE_REV = "47ebe2202cfa1498fce8e8b3d6a04e321fa5589e"
HF_REV = "0b51ed562312c37b3fadcbf790496b277d350e42"
TASKS = ("matbench_jdft2d", "matbench_expt_gap", "matbench_phonons")
SEEDS = (42, 123, 456, 789, 1024)
JD_CONFIG = dict(d_attn=32, nhead=4, d_hidden=64, ff_dim=96, dropout=0.2, max_steps=16)
GAP_CONFIG = dict(d_attn=40, nhead=4, d_hidden=72, ff_dim=108, dropout=0.15, max_steps=16)
CHECKPOINTS = {
    "expt_gap": "2f4658f262e0f3501e5716c35184fbcc86a4bc28765fbcbcc34756ce1ebf0976",
    "phonons": "47fe2ab26addf64bfc1e78c6f6e9b02e408ee290b4f51fb91d85d5b270c51193",
}
SOURCE_HASHES = {
    "archive/matbench_phonons/phonons_v6 new.py": "8fe6d15ebc79b3835e8b3b48b80b9138f92783a32462a5ff2e4d5986ac805f51",
    "matbench_phonons/dataset_builder.py": "678e0c634ed0ded219d5b5f94a0ef4d4c52f10ef1b530c4253bb52baa6bc7549",
    "matbench_jdft2d/model.py": "3acd2b0eb4b1a6bb1d6bdb9690733a0c4d0410f8bfc8998cc5d9bd5cb7a3ee26",
    "matbench_expt_gap/model.py": "72d525717a5ec935a820760e0013eee3655e3bdaed868463a9d5991f9fc52a2b",
}
JDFT2D_SHA = "c1b68302c7eda1db75ecfdc655e97ac094351f2ae500f970ddc95f96bfba375c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, dest, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as temp:
            candidate = Path(temp) / dest.name
            urlretrieve(url, candidate)
            if expected and digest(candidate) != expected:
                raise ValueError(f"Unexpected SHA-256 for {url}")
            os.replace(candidate, dest)
    if expected and digest(dest) != expected:
        raise ValueError(f"Unexpected SHA-256 for {dest}")
    return dest


def source(cache, path):
    url = f"https://raw.githubusercontent.com/Rtx09x/TRIADS/{SOURCE_REV}/{path.replace(' ', '%20')}"
    local = download(url, cache / "source" / SOURCE_REV / path, SOURCE_HASHES[path])
    spec = importlib.util.spec_from_file_location(local.stem.replace(" ", "_"), local)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mat2vec(cache):
    manifest = json.loads((HERE / "mat2vec_sha256.json").read_text())
    output = cache / "mat2vec"
    for name, entry in manifest["files"].items():
        url = manifest["source"] + name + "?generation=" + entry["gcs_generation"]
        download(url, output / name, entry["sha256"])
    return output


def published(cache, name):
    path = f"weights/{name}/weights.pt"
    url = f"https://huggingface.co/Rtx09x/TRIADS/resolve/{HF_REV}/{path}"
    return torch.load(download(url, cache / "checkpoints" / name / "weights.pt",
                               CHECKPOINTS[name]), map_location="cpu", weights_only=True)


def scaled(values, train):
    values = StandardScaler().fit(values[train]).transform(values)
    return torch.from_numpy(np.nan_to_num(values, nan=0.0).astype(np.float32))


def splits(task):
    ids = task.df.index.to_numpy()
    legacy = KFold(n_splits=5, shuffle=True, random_state=18012019).split(ids)
    for fold, (train, test) in zip(task.folds, legacy, strict=True):
        official_train, _ = task.get_train_and_val_data(fold)
        official_test = task.get_test_data(fold)
        if set(ids[train]) != set(official_train.index) or set(ids[test]) != set(official_test.index):
            raise ValueError(f"{task.dataset_name} fold {fold} differs from Matbench")
        yield fold, train, test, official_test.index


def inner_fit(module, targets, outer, seed, fold):
    fit, _ = module.strat_split(targets[outer], 0.15, seed + fold)
    return outer[fit]


def record(task, fold, test, official_ids, predictions):
    keys = task.df.index[test]
    if len(predictions) != len(keys) or not torch.isfinite(predictions).all():
        raise ValueError(f"{task.dataset_name} fold {fold} has invalid predictions")
    lookup = dict(zip(keys, predictions.tolist(), strict=True))
    task.record(fold, [lookup[key] for key in official_ids],
                params={"inference": "checkpoint replay", "triads_source": SOURCE_REV})


def hybrid_predict(module, checkpoint, config, x, batch_size):
    hidden, pooled = checkpoint["pool.0.weight"].shape
    attention = checkpoint["tok_proj.0.weight"].shape[0]
    if (hidden, attention) != (config["d_hidden"], config["d_attn"]):
        raise ValueError("Checkpoint dimensions differ from the archived run")
    model = module.DeepHybridTRM(n_extra=pooled - attention, **config)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in x.split(batch_size)])


def jdft2d(task, cache, embedding):
    module = source(cache, "matbench_jdft2d/model.py")
    structures = task.df[task.metadata.input_type].tolist()
    features = module.ExfoliationFeaturizer(cache=str(embedding)).featurize_all(
        [s.composition for s in structures], structures
    )
    targets = task.df[task.metadata.target].to_numpy(dtype=np.float32)
    archive = HERE / "jdft2d_models_v4.zip"
    if digest(archive) != JDFT2D_SHA:
        raise ValueError("JDFT2D checkpoint archive hash mismatch")
    with ZipFile(archive) as original:
        for fold, outer, test, official_ids in splits(task):
            predictions = []
            for seed in SEEDS:
                name = f"jdft2d_models_v4/jdft2d_75K_s{seed}_f{fold + 1}.pt"
                saved = torch.load(io.BytesIO(original.read(name)), map_location="cpu", weights_only=True)
                if (saved["fold"], saved["seed"], saved["n_extra"]) != (fold + 1, seed, features.shape[1] - 332):
                    raise ValueError(f"Unexpected metadata for {name}")
                fit = inner_fit(module, targets, outer, seed, fold)
                pred = hybrid_predict(module, saved["model_state"], JD_CONFIG,
                                      scaled(features, fit)[test], module.BATCH_SIZE)
                mae = float((pred - torch.from_numpy(targets[test])).abs().mean())
                if abs(mae - saved["test_mae"]) > 0.01:
                    raise ValueError(f"Unexpected MAE for {name}: {mae}")
                predictions.append(pred)
            record(task, fold, test, official_ids, torch.stack(predictions).mean(0))


def gap(task, cache, embedding):
    module = source(cache, "matbench_expt_gap/model.py")
    torch.set_num_threads(2)
    features = BandGapFeaturizer(cache=str(embedding)).featurize_all(
        [Composition(value) for value in task.df[task.metadata.input_type]]
    )
    targets = task.df[task.metadata.target].to_numpy(dtype=np.float32)
    entries = {entry["fold"] - 1: entry for entry in published(cache, "expt_gap")["folds"]}
    for fold, outer, test, official_ids in splits(task):
        saved = entries[fold]
        if saved["seed"] != 42 or features.shape[1] != 354:
            raise ValueError("Unexpected band-gap seed or feature width")
        fit = inner_fit(module, targets, outer, 42, fold)
        predictions = hybrid_predict(module, saved["model_state"], GAP_CONFIG,
                                     scaled(features, fit)[test], 256)
        record(task, fold, test, official_ids, predictions)


def phonons(task, cache, embedding):
    module = source(cache, "archive/matbench_phonons/phonons_v6 new.py")
    builder = source(cache, "matbench_phonons/dataset_builder.py")
    structures = task.df[task.metadata.input_type].tolist()
    table = builder.build_element_table()
    graphs = [builder.build_crystal_graph(s, table) for s in structures]
    physics = torch.stack([builder.compute_global_physics(g, s, table)
                           for g, s in zip(graphs, structures, strict=True)]).numpy()
    features = builder.CompositionFeaturizer(cache=str(embedding)).featurize_all(
        [s.composition for s in structures], structures
    )
    targets = task.df[task.metadata.target].to_numpy(dtype=np.float32)
    entries = {entry["fold"] - 1: entry["model_state"]
               for entry in published(cache, "phonons")["folds"]}
    for fold, outer, test, official_ids in splits(task):
        saved = entries[fold]
        config = saved["config"]
        fit = inner_fit(module, targets, outer, saved["seed"], fold)
        y_fit = torch.from_numpy(targets[fit])
        mean, std = saved["tgt_mean"], saved["tgt_std"]
        if not np.allclose([float(y_fit.mean()), float(y_fit.std()) + 1e-8], [mean, std]):
            raise ValueError(f"Phonons fold {fold} target normalization mismatch")
        model = module.PhononV6(config["comp_dim"], config["gp_dim"], d=config["d"],
                               n_cycles=config["cycles"], n_heads=config["n_heads"])
        model.load_state_dict(saved["model_state_dict"], strict=True)
        model.eval()
        loader = module.Loader(graphs, scaled(features, fit), scaled(physics, fit),
                               torch.zeros(len(targets)), test, module.BATCH_SIZE, torch.device("cpu"))
        torch.manual_seed(saved["seed"] + fold)
        with torch.inference_mode():
            predictions = torch.cat([model(c, p, g) for c, p, g, _ in loader]) * std + mean
        record(task, fold, test, official_ids, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    bench = MatbenchBenchmark(autoload=False, subset=list(TASKS))
    embedding = mat2vec(args.cache)
    for name, run in zip(TASKS, (jdft2d, gap, phonons), strict=True):
        task = bench.tasks_map[name]
        task.load()
        run(task, args.cache, embedding)
    errors = bench.validate()
    if errors:
        raise ValueError(errors)
    bench.to_file(str(args.output))


if __name__ == "__main__":
    main()
