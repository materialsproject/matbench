#!/usr/bin/env python3
"""Fresh training of all Matbench tasks with one declared stability protocol.

Protocol 5 retains the isolated grouped-extrema repair and uses a normalized
uncertainty-scale floor, global gradient clipping, and per-step finite checks.
This changes the training protocol; it is not numerically equivalent to v2.
All 13 tasks start new searches and refits under the same policy. No previous model,
selection, prediction, or score is imported.

The supplied task plan declares the search before execution. Each official
outer fold selects its own configuration and epoch on its own inner holdout.
Outer test scores are computed only after all five ensembles are complete.
Every epoch checkpoint includes optimizer, scheduler, random states, and the
training-loader generator. Stage-two training continues stage-one weights.

--smoke is a separate, reduced protocol for timing and execution checks. It
cannot produce results.json.gz or compute outer test scores.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path

import aviary
import aviary.segments as aviary_segments
import matbench
import numpy as np
import pandas as pd
import torch
from aviary.data import Normalizer
from aviary.roost.data import collate_batch
from aviary.roost.model import Roost
from aviary.utils import initialize_losses, initialize_model, initialize_optim
from matbench.bench import MatbenchBenchmark
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pymatgen.core import Composition, Element, Structure
from torch.utils.data import DataLoader, Dataset

# Load this directory's adapter, never a same-named module from another run.
_repair_spec = importlib.util.spec_from_file_location(
    "roost_all_tasks_v3_scatter_extrema", Path(__file__).with_name("scatter_extrema.py"),
)
_repair_module = importlib.util.module_from_spec(_repair_spec)
_repair_spec.loader.exec_module(_repair_module)
_stability_spec = importlib.util.spec_from_file_location(
    "roost_all_tasks_v3_training_stability", Path(__file__).with_name("training_stability.py"),
)
_stability_module = importlib.util.module_from_spec(_stability_spec)
_stability_spec.loader.exec_module(_stability_module)
_ACTIVE_REPAIR = None
_ACTIVE_REPAIR_FILES = None
_ACTIVE_SCATTER = None

class TrainingNumericsError(RuntimeError):
    """Only numerical failures may eliminate a candidate without aborting."""


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _normalized_repair_provenance(raw):
    """Keep identity portable; filesystem locations are diagnostic-only."""
    identity = {key: plain(value) for key, value in raw.items()
                if key not in {"source", "segments_source", "original_scatter_source"}}
    for source_key, identity_key in (
        ("source", "adapter_sha256"),
        ("segments_source", "segments_source_sha256"),
        ("original_scatter_source", "original_scatter_source_sha256"),
    ):
        if raw[source_key] is None:
            raise ValueError(f"Missing numerical repair source: {source_key}")
        identity[identity_key] = raw[source_key]["sha256"]
    return identity


def numerical_repair_identity():
    """Assert the live repair and source files; return its portable identity."""
    if _ACTIVE_REPAIR is None or aviary_segments.scatter_reduce is not _ACTIVE_SCATTER:
        raise RuntimeError("The source-identified numerical repair scope is not active")
    if getattr(_ACTIVE_SCATTER, "__roost_numerics_fix__", None) != _repair_module.FIX_ID:
        raise RuntimeError("The active numerical repair callable has a different identity")
    for path, expected in _ACTIVE_REPAIR_FILES.items():
        if file_digest(path) != expected:
            raise ValueError("Numerical repair or upstream source changed during this process")
    return json.loads(json.dumps(_ACTIVE_REPAIR))


@contextmanager
def numerical_repair_scope():
    """Cover the complete model-training AND prediction lifetime."""
    global _ACTIVE_REPAIR, _ACTIVE_REPAIR_FILES, _ACTIVE_SCATTER
    if _ACTIVE_REPAIR is not None:
        raise RuntimeError("The numerical repair scope is already active")
    with _repair_module.patched_roost_scatter() as raw:
        _ACTIVE_REPAIR = _normalized_repair_provenance(raw)
        _ACTIVE_REPAIR_FILES = {
            raw[key]["path"]: raw[key]["sha256"]
            for key in ("source", "segments_source", "original_scatter_source")
        }
        _ACTIVE_SCATTER = aviary_segments.scatter_reduce
        try:
            # Check actual behavior rather than trusting only an identity label.
            example = torch.tensor([[100.0], [0.0]], device="cpu")
            indices = torch.tensor([0, 0], device="cpu")
            result = _ACTIVE_SCATTER(example, indices, dim=0, reduce="amax")
            if not torch.equal(result, torch.tensor([[100.0]], device="cpu")):
                raise RuntimeError("Active numerical repair failed its grouped-max check")
            yield numerical_repair_identity()
        finally:
            _ACTIVE_REPAIR = _ACTIVE_REPAIR_FILES = _ACTIVE_SCATTER = None


def assert_numerical_repair(protocol=None, model=None):
    current = numerical_repair_identity()
    if protocol is not None:
        if protocol.get("protocol_version") != 5:
            raise ValueError("This runner requires a new version-5 protocol")
        if protocol.get("numerical_repair") != current or protocol.get("numerical_repair_sha256") != digest(current):
            raise ValueError("Frozen numerical repair identity differs from the active implementation")
        if protocol.get("runner_sha256") != file_digest(__file__):
            raise ValueError("Frozen runner source identity differs from the active implementation")
        assert_training_stability(protocol=protocol)
    if model is not None and getattr(model, "_numerical_repair_identity", None) != current:
        raise ValueError("Model was not constructed under this numerical repair identity")
    if model is not None:
        assert_training_stability(model=model)
    return current


def training_stability_identity():
    return _stability_module.training_stability_identity()


def assert_training_stability(protocol=None, model=None):
    current = training_stability_identity()
    if protocol is not None and (protocol.get("training_stability") != current or
                                 protocol.get("training_stability_sha256") != digest(current)):
        raise ValueError("Frozen training stability identity differs from the active implementation")
    if model is not None and getattr(model, "_training_stability_identity", None) != current:
        raise ValueError("Model was not constructed under this training stability identity")
    return current


def validate_existing_run_identity(output):
    """Reject older protocols before writing even a status/lock file."""
    output = Path(output)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        assert_numerical_repair(read_json(protocol_path))
    elif output.exists() and (any(output.glob("fold_*")) or (output / "results.json.gz").exists()):
        raise ValueError("Existing training artifacts have no version-5 protocol; choose a new output directory")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_checkpoint(path, state):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def update_status(args, **updates):
    """Publish a read-only monitoring snapshot; no command channel is exposed."""
    if not hasattr(args, "output"):
        return  # The low-level helper can also be used by isolated unit tests.
    path = Path(args.output) / "status.json"
    status = read_json(path) if path.exists() else {}
    status.update(plain(updates))
    status["updated_utc"] = utc_now()
    status["pid"] = os.getpid()
    if hasattr(args, "started_monotonic"):
        status["invocation_wall_seconds"] = time.perf_counter() - args.started_monotonic
    write_json(path, status)


def source_info(module):
    root = Path(module.__file__).parent
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    files = {
        str(path.relative_to(root)): file_digest(path)
        for path in sorted(root.rglob("*.py"))
    }
    if module.__name__ == "aviary":
        embedding = root / "embeddings/element/matscholar200.json"
        files[str(embedding.relative_to(root))] = file_digest(embedding)
    return {"commit": revision, "source_sha256": digest(files), "files": files}


def versions():
    distributions = {}
    for name in ("aviary-models", "matbench", "matminer", "torch", "numpy",
                 "pandas", "pymatgen", "scikit-learn", "monty"):
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = "not installed as distribution"
    return {
        "python": platform.python_version(), "distributions": distributions,
        "sources": {"aviary": source_info(aviary), "matbench": source_info(matbench)},
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_state(generator, device, validation_generator=None):
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
        "loader_generator": generator.get_state(),
        "validation_loader_generator": None if validation_generator is None else validation_generator.get_state(),
    }


def restore_random_state(state, generator, device, validation_generator=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    generator.set_state(state["loader_generator"].cpu())
    if validation_generator is not None:
        validation_generator.set_state(state["validation_loader_generator"].cpu())
    if state["torch_cuda"] is not None:
        if not device.startswith("cuda"):
            raise ValueError("Cannot resume a CUDA trial on a CPU")
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)


def composition_payload(value):
    """Exact elemental fractions; discard all structural coordinates/features."""
    composition = value.composition if isinstance(value, Structure) else Composition(value)
    composition = composition.element_composition.fractional_composition
    payload = sorted(
        [[Element(symbol).Z, float(amount)] for symbol, amount in composition.get_el_amt_dict().items()]
    )
    if not payload or any(not math.isfinite(weight) or weight <= 0 for _, weight in payload):
        raise ValueError("Invalid atomic fractions")
    if not math.isclose(sum(weight for _, weight in payload), 1.0, abs_tol=1e-10):
        raise ValueError("Atomic fractions must sum to one")
    return payload


class FeatureStore:
    """One label-free graph cache reused by all folds, candidates and refits."""

    def __init__(self, inputs, cache_dir=None):
        self.ids = list(map(str, inputs.index))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Feature-store IDs must be unique")
        self.payloads, self.row_indices = [], []
        unique = {}
        sha = hashlib.sha256()
        for material_id, value in zip(self.ids, inputs, strict=True):
            payload = composition_payload(value)
            sha.update(canonical({"id": material_id, "elements": payload}) + b"\n")
            key = canonical(payload)
            if key not in unique:
                unique[key] = len(self.payloads)
                self.payloads.append(payload)
            self.row_indices.append(unique[key])
        self.input_sha256 = sha.hexdigest()
        self.by_id = dict(zip(self.ids, self.row_indices, strict=True))
        self.graphs = {}
        self.npz_sha256 = None
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"{self.input_sha256}.npz"
            offsets, atomic_numbers, fractions = [0], [], []
            for payload in self.payloads:
                atomic_numbers.extend(row[0] for row in payload)
                fractions.extend(row[1] for row in payload)
                offsets.append(len(atomic_numbers))
            expected = {
                "ids": np.asarray(self.ids), "row_indices": np.asarray(self.row_indices, dtype=np.int64),
                "offsets": np.asarray(offsets, dtype=np.int64),
                "atomic_numbers": np.asarray(atomic_numbers, dtype=np.int64),
                "atomic_fractions": np.asarray(fractions, dtype=np.float64),
            }
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as stored:
                    if set(stored.files) != set(expected) or any(not np.array_equal(stored[key], value) for key, value in expected.items()):
                        raise ValueError("Input graph cache differs from official source inputs")
            else:
                temp = cache_path.with_suffix(".npz.tmp")
                with temp.open("wb") as handle:
                    np.savez_compressed(handle, **expected)
                temp.replace(cache_path)
            self.npz_sha256 = file_digest(cache_path)

    def graph(self, material_id):
        index = self.by_id[str(material_id)]
        if index not in self.graphs:
            payload = self.payloads[index]
            n_elements = len(payload)
            self.graphs[index] = (
                torch.tensor([row[1] for row in payload], dtype=torch.float32).view(-1, 1),
                torch.tensor([row[0] for row in payload], dtype=torch.long),
                torch.arange(n_elements).repeat_interleave(n_elements),
                torch.arange(n_elements).repeat(n_elements),
            )
        return self.graphs[index]

    def metadata(self):
        return {
            "schema": "element_graph_v1", "input_sha256": self.input_sha256,
            "n_samples": len(self.ids), "n_unique_compositions": len(self.payloads),
            "elements": sorted({row[0] for payload in self.payloads for row in payload}),
            "npz_sha256": self.npz_sha256,
        }


class CachedCompositionData(Dataset):
    def __init__(self, frame, store, task_type):
        self.ids = frame.material_id.tolist()
        dtype = torch.long if task_type == "classification" else torch.float32
        self.targets = torch.tensor(frame.target.to_numpy(), dtype=dtype).reshape(-1, 1)
        self.store, self.task_type = store, task_type
        # Cache only this split's labels; the shared FeatureStore remains label-free.
        # Row tuples and target views are built once, not once per sample/epoch.
        self.rows = [
            (store.graph(material_id), [self.targets[index]], material_id, str(store.by_id[material_id]))
            for index, material_id in enumerate(self.ids)
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.rows[index]


def dataframe(inputs, targets=None):
    if targets is not None and not inputs.index.equals(targets.index):
        raise ValueError("Input/target ID mismatch")
    return pd.DataFrame({
        "material_id": inputs.index.astype(str).to_numpy(),
        "target": np.zeros(len(inputs)) if targets is None else targets.to_numpy(),
    })


def make_loader(frame, batch_size, shuffle, generator, store, task_type):
    return DataLoader(
        CachedCompositionData(frame, store, task_type), batch_size=batch_size,
        shuffle=shuffle, drop_last=False, num_workers=0,
        collate_fn=collate_batch, generator=generator,
    )


@torch.no_grad()
def predict(model, data_loader, normalizer, expected_ids):
    assert_numerical_repair(model=model)
    _, outputs, ids = model.predict(data_loader, verbose=False)
    if list(map(str, ids[0])) != list(map(str, expected_ids)):
        raise AssertionError("Predictions changed sample order")
    # Both robust [mean, log_std] and ordinary [mean] regression store mean first.
    if model.task_dict["target"] == "classification":
        values = outputs[0].softmax(dim=1)[:, 1].detach().cpu().numpy().astype(float)
    else:
        means = outputs[0][:, 0].detach().cpu()
        values = normalizer.denorm(means).numpy().astype(float)
    if values.shape != (len(expected_ids),) or not np.isfinite(values).all():
        raise TrainingNumericsError("Non-finite or invalid predictions")
    if model.task_dict["target"] == "classification" and ((values < 0).any() or (values > 1).any()):
        raise TrainingNumericsError("Classification predictions must be probabilities")
    return values


def evaluate_training_epoch(model, data_loader, optimizer, normalizer, loss_function, task_type):
    """Train with the frozen floor/clip/finite-check stability implementation."""
    assert_numerical_repair(model=model)
    model.train()
    total_loss = torch.zeros((), device=model.device)
    total_absolute_error = torch.zeros((), device=model.device)
    count = 0
    largest_gradient_norm = 0.0
    for inputs, targets, *_ in data_loader:
        inputs = [tensor.to(model.device) for tensor in inputs]
        target = targets[0].reshape(-1).to(model.device)
        output = model(*inputs)[0]
        optimizer.zero_grad(set_to_none=True)
        try:
            _stability_module.assert_finite(output, "model output")
            _stability_module.assert_finite(target, "training target")
            if task_type == "classification":
                loss = torch.nn.functional.cross_entropy(output, target.long())
            else:
                normalized = normalizer.norm(target)
                if model.robust:
                    mean, log_std = output.unbind(dim=1)
                    loss = _stability_module.robust_l1_loss_with_floor(mean, log_std, normalized)
                else:
                    mean = output[:, 0]
                    loss = loss_function(mean, normalized)
                total_absolute_error += (normalizer.denorm(mean.detach()) - target).abs().sum()
            _stability_module.assert_finite(loss, "training loss")
            loss.backward()
            step_metrics = _stability_module.guarded_optimizer_step(model, optimizer)
            largest_gradient_norm = max(largest_gradient_norm, step_metrics["gradient_norm_before_clip"])
        except _stability_module.StabilityNumericsError as error:
            raise TrainingNumericsError(str(error)) from error
        total_loss += loss.detach() * len(target)
        count += len(target)
    values = {"Loss": float(total_loss.cpu()) / count}
    values["LargestGradientNormBeforeClip"] = largest_gradient_norm
    if task_type == "regression":
        values["MAE"] = float(total_absolute_error.cpu()) / count
    return values


def score_validation(targets, predictions, protocol):
    if protocol["task_metadata"]["task_type"] == "classification":
        return float(roc_auc_score(np.asarray(targets, dtype=int), predictions))
    return float(np.mean(np.abs(predictions - np.asarray(targets, dtype=float))))


def score_key(score, protocol):
    return -score if protocol["selection_metric"]["direction"] == "max" else score


def model_parameters(candidate, protocol, device):
    shared = protocol["fixed_model_settings"]
    keys = ("elem_embedding", "elem_fea_len", "n_graph", "elem_heads", "elem_gate",
            "elem_msg", "cry_heads", "cry_gate", "cry_msg")
    return {
        **{key: shared[key] for key in keys},
        "task_dict": {"target": protocol["task_metadata"]["task_type"]},
        "n_targets": [2 if protocol["task_metadata"]["task_type"] == "classification" else 1], "device": device,
        "robust": candidate["robust"], "trunk_hidden": candidate["trunk_hidden"],
        "out_hidden": candidate["out_hidden"],
    }


def make_model(candidate, protocol, device):
    identity = assert_numerical_repair(protocol)
    model = initialize_model(Roost, model_parameters(candidate, protocol, device), device=device)
    model.elem_embedding.weight.requires_grad_(candidate["embedding_trainable"])
    model._numerical_repair_identity = identity
    model._training_stability_identity = assert_training_stability(protocol)
    return model


def trial_identity(protocol_hash, fold, candidate, seed, kind, training_ids, validation_ids):
    return {
        "protocol_sha256": protocol_hash, "fold": fold, "candidate": candidate,
        "seed": seed, "kind": kind, "training_ids_sha256": digest(training_ids),
        "validation_ids_sha256": digest(validation_ids),
    }


def train_until(trial_dir, candidate, train_frame, val_frame, target_epochs,
                seed, fold, kind, protocol, protocol_hash, args, context=None):
    """Resume exactly from last.pt; target_epochs is an absolute epoch count."""
    assert_numerical_repair(protocol)
    if protocol_hash != digest(protocol):
        raise ValueError("Supplied protocol hash differs from the frozen protocol")
    trial_dir.mkdir(parents=True, exist_ok=True)
    identity = trial_identity(
        protocol_hash, fold, candidate, seed, kind, train_frame.material_id.tolist(),
        [] if val_frame is None else val_frame.material_id.tolist(),
    )
    identity["context"] = context
    identity_hash = digest(identity)
    phase = kind
    if kind == "search":
        phase = "search_stage_one" if target_epochs <= protocol["stage_one_epochs"] else "search_stage_two"
    update_status(
        args, state="running", phase=phase, fold=fold, candidate=candidate["id"],
        seed=seed, trial=str(trial_dir), epoch=0, target_epoch=target_epochs,
        error=None, resumed=False, validation_score=None,
        best_validation_score=None, best_epoch=None,
    )
    identity_path = trial_dir / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError(f"Trial identity mismatch: {trial_dir}")
    write_json(identity_path, identity)
    failure_path = trial_dir / "failed.json"
    if failure_path.exists():
        failure = read_json(failure_path)
        if failure["identity_sha256"] != identity_hash:
            raise ValueError("Failed trial identity mismatch")
        raise TrainingNumericsError(f"Previously failed trial: {trial_dir}")

    set_seed(seed)
    task_type = protocol["task_metadata"]["task_type"]
    generator = torch.Generator().manual_seed(seed)
    val_generator = None if val_frame is None else torch.Generator().manual_seed(seed + 1)
    train_loader = make_loader(train_frame, protocol["batch_size"], True, generator, args.feature_store, task_type)
    val_loader = None if val_frame is None else make_loader(
        val_frame, protocol["batch_size"], False, val_generator, args.feature_store, task_type,
    )
    model = make_model(candidate, protocol, args.device)
    optimizer, scheduler = initialize_optim(
        model, optim=protocol["fixed_model_settings"]["optimizer"],
        learning_rate=candidate["learning_rate"],
        weight_decay=protocol["fixed_model_settings"]["weight_decay"],
        momentum=0.9, device=args.device, milestones=(),
    )
    normalizer = None
    # These zero-dimensional statistics stay on CPU, as in upstream Aviary.
    # PyTorch supports their scalar arithmetic with both CPU and CUDA targets.
    if task_type == "regression":
        normalizer = Normalizer()
        normalizer.fit(torch.tensor(train_frame.target.to_numpy(), dtype=torch.float32))
        if not torch.isfinite(normalizer.std) or normalizer.std <= 0:
            raise ValueError("Training target scale must be positive and finite")
    losses = initialize_losses({"target": task_type}, {"target": "CSE" if task_type == "classification" else "L1"}, robust=candidate["robust"])
    history = []
    start_epoch = 0
    best_score, best_epoch = None, None
    checkpoint_path = trial_dir / "last.pt"
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["identity_sha256"] != identity_hash:
            raise ValueError(f"Checkpoint identity mismatch: {checkpoint_path}")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        normalizer = None if state["normalizer"] is None else Normalizer.from_state_dict(state["normalizer"])
        start_epoch = state["epoch"]
        history = state["history"]
        best_score, best_epoch = state["best_validation_score"], state["best_epoch"]
        if [row["epoch"] for row in history] != list(range(1, start_epoch + 1)):
            raise ValueError("Checkpoint history does not match completed epochs")
        restore_random_state(state["random_state"], generator, args.device, val_generator)
        # last.pt is authoritative if interruption happened before the JSON copy.
        write_json(trial_dir / "history.json", history)
        print(f"Resume {kind} fold={fold} {candidate['id']} epoch={start_epoch}", flush=True)
        update_status(args, epoch=start_epoch, resumed=True)

    try:
        for epoch in range(start_epoch + 1, target_epochs + 1):
            began = time.perf_counter()
            train_metrics = evaluate_training_epoch(model, train_loader, optimizer, normalizer, losses["target"][1], task_type)
            if not all(np.isfinite(value) for value in train_metrics.values()):
                raise TrainingNumericsError("Training metrics became non-finite")
            val_score = None
            if val_loader is not None:
                val_predictions = predict(model, val_loader, normalizer, val_frame.material_id.tolist())
                val_score = score_validation(val_frame.target.to_numpy(), val_predictions, protocol)
                if best_score is None or score_key(val_score, protocol) < score_key(best_score, protocol):
                    best_score, best_epoch = val_score, epoch
                    # Auditable best model; continuing training always uses last.pt.
                    write_checkpoint(trial_dir / "best.pt", {
                        "identity_sha256": identity_hash, "state_dict": model.state_dict(),
                        "normalizer": None if normalizer is None else normalizer.state_dict(), "epoch": epoch,
                        "validation_score": val_score, "model_params": model.model_params,
                    })
            row = {
                "epoch": epoch, "training_metrics": plain(train_metrics),
                "validation_score": val_score, "best_validation_score": best_score,
                "best_epoch": best_epoch, "seconds": time.perf_counter() - began,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(row)
            # Capture the *post-step* scheduler and RNG states for the next epoch.
            scheduler.step()
            state = {
                "identity_sha256": identity_hash, "epoch": epoch,
                "model_params": model.model_params, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "normalizer": None if normalizer is None else normalizer.state_dict(), "history": history,
                "best_validation_score": best_score, "best_epoch": best_epoch,
                "random_state": random_state(generator, args.device, val_generator),
            }
            write_checkpoint(checkpoint_path, state)
            write_json(trial_dir / "history.json", history)
            update_status(
                args, epoch=epoch, target_epoch=target_epochs,
                epoch_seconds=row["seconds"], validation_score=val_score,
                best_validation_score=best_score, best_epoch=best_epoch,
                checkpoint=str(checkpoint_path),
            )
            if epoch <= 2 or epoch % args.log_every == 0 or epoch == target_epochs:
                validation_text = "" if val_score is None else f" val={val_score:.5f} best={best_score:.5f}"
                print(
                    f"{kind} fold={fold} {candidate['id']} seed={seed} "
                    f"epoch={epoch}/{target_epochs}{validation_text} ({row['seconds']:.2f}s)", flush=True,
                )
    except TrainingNumericsError as error:
        write_json(failure_path, {
            "identity_sha256": identity_hash, "reason": str(error),
            "last_completed_epoch": history[-1]["epoch"] if history else 0,
            "failed_utc": utc_now(),
        })
        update_status(args, state="candidate_numerical_failure", error=str(error))
        raise
    if len(history) < target_epochs:
        raise AssertionError("Trial ended before the requested absolute epoch")
    return {
        "identity_sha256": identity_hash, "candidate_id": candidate["id"],
        "seed": seed, "epochs_completed": len(history), "history": history,
        "best_epoch": best_epoch, "best_validation_score": best_score,
        "checkpoint_sha256": file_digest(checkpoint_path),
    }


def fold_frames(task, fold, protocol, fold_dir):
    inputs, targets = task.get_train_and_val_data(fold)
    full_frame = dataframe(inputs, targets)
    train_indices, val_indices = train_test_split(
        np.arange(len(full_frame)), test_size=protocol["validation_fraction"],
        random_state=protocol["split_seed_base"] + fold, shuffle=True,
        stratify=full_frame.target.to_numpy() if protocol["task_metadata"]["task_type"] == "classification" else None,
    )
    if protocol["limit_train"]:
        train_indices = train_indices[:protocol["limit_train"]]
    train_frame = full_frame.iloc[train_indices].reset_index(drop=True)
    val_frame = full_frame.iloc[val_indices].reset_index(drop=True)
    test_ids = list(map(str, task.get_test_data(fold, include_target=False).index))
    train_ids, val_ids = train_frame.material_id.tolist(), val_frame.material_id.tolist()
    if set(train_ids) & set(val_ids) or (set(train_ids) | set(val_ids)) & set(test_ids):
        raise AssertionError("Inner training, validation and outer testing overlap")
    split = {
        "fold": fold, "seed": protocol["split_seed_base"] + fold,
        "outer_training_ids": full_frame.material_id.tolist(),
        "inner_training_ids": train_ids, "inner_validation_ids": val_ids,
        "outer_test_ids": test_ids,
    }
    path = fold_dir / "split.json"
    if path.exists() and read_json(path) != split:
        raise ValueError("Persisted split differs from current official split")
    write_json(path, split)
    return full_frame, train_frame, val_frame


def ranking_row(result, through_epoch, protocol):
    history = result["history"][:through_epoch]
    if len(history) != through_epoch:
        raise ValueError("Cannot rank an unfinished candidate")
    best = min(history, key=lambda row: (score_key(row["validation_score"], protocol), row["epoch"]))
    return {
        "candidate_id": result["candidate_id"],
        "validation_score": best["validation_score"], "best_epoch": best["epoch"],
        "through_epoch": through_epoch, "history_sha256": digest(history),
    }


def sorted_ranking(rows, protocol):
    order = {candidate["id"]: index for index, candidate in enumerate(protocol["candidates"])}
    return sorted(rows, key=lambda row: (score_key(row["validation_score"], protocol), order[row["candidate_id"]]))


def verify_selection(fold_dir, protocol, protocol_hash):
    selection = read_json(fold_dir / "selection.json")
    stage_one = read_json(fold_dir / "stage_one.json")
    if selection["protocol_sha256"] != protocol_hash or stage_one["protocol_sha256"] != protocol_hash:
        raise ValueError("Selection protocol mismatch")
    if selection["stage_one_sha256"] != digest(stage_one):
        raise ValueError("Stage-one ranking changed after promotion")
    for ranking in (stage_one["ranking"], selection["final_ranking"]):
        if ranking != sorted_ranking(ranking, protocol):
            raise ValueError("Candidate ranking is not ordered by the declared validation rule")
        for row in ranking:
            trial_dir = fold_dir / "search" / row["candidate_id"]
            history = read_json(trial_dir / "history.json")[:row["through_epoch"]]
            result = {"history": history, "candidate_id": row["candidate_id"]}
            if ranking_row(result, row["through_epoch"], protocol) != {key: value for key, value in row.items() if key != "checkpoint_sha256"}:
                raise ValueError("Candidate ranking does not match its saved validation history")
            if "checkpoint_sha256" in row and file_digest(trial_dir / "last.pt") != row["checkpoint_sha256"]:
                raise ValueError("Finalist checkpoint changed after model selection")
    expected_promoted = [row["candidate_id"] for row in stage_one["ranking"][:protocol["promote"]]]
    if stage_one["promoted"] != expected_promoted:
        raise ValueError("Promotion differs from the declared validation ranking")
    if not set(row["candidate_id"] for row in selection["final_ranking"]) <= set(expected_promoted):
        raise ValueError("An unpromoted candidate entered final selection")
    winner = selection["final_ranking"][0]
    candidate = next(item for item in protocol["candidates"] if item["id"] == winner["candidate_id"])
    if selection["candidate"] != candidate or selection["selected_epoch"] != winner["best_epoch"]:
        raise ValueError("Selected configuration/epoch differ from validation winner")
    return selection


def search_fold(fold, train_frame, val_frame, fold_dir, protocol, protocol_hash, args):
    if (fold_dir / "selection.json").exists():
        print(f"Fold {fold}: reusing verified inner-validation selection", flush=True)
        return verify_selection(fold_dir, protocol, protocol_hash)

    candidates = {candidate["id"]: candidate for candidate in protocol["candidates"]}
    seed = protocol["search_seed_base"] + protocol["fold_seed_stride"] * fold
    stage_one_path = fold_dir / "stage_one.json"
    stage_one_rows = []
    failures = []
    for candidate in protocol["candidates"]:
        try:
            result = train_until(
                fold_dir / "search" / candidate["id"], candidate, train_frame, val_frame,
                protocol["stage_one_epochs"], seed, fold, "search", protocol, protocol_hash, args,
            )
        except TrainingNumericsError:
            # If this finalist failed later in stage two, its completed stage-one
            # result remains part of the already-frozen promotion decision.
            history_path = fold_dir / "search" / candidate["id"] / "history.json"
            history = read_json(history_path) if history_path.exists() else []
            if stage_one_path.exists() and len(history) >= protocol["stage_one_epochs"]:
                result = {"history": history, "candidate_id": candidate["id"]}
            else:
                failures.append(candidate["id"])
                continue
        stage_one_rows.append(ranking_row(result, protocol["stage_one_epochs"], protocol))
    stage_one_rows = sorted_ranking(stage_one_rows, protocol)
    if len(stage_one_rows) < protocol["promote"]:
        raise RuntimeError("Too few successful candidates for the declared promotion count")
    stage_one = {
        "protocol_sha256": protocol_hash, "fold": fold, "ranking": stage_one_rows,
        "failed_candidates": failures,
        "promoted": [row["candidate_id"] for row in stage_one_rows[:protocol["promote"]]],
    }
    if stage_one_path.exists() and read_json(stage_one_path) != stage_one:
        raise ValueError("Recomputed stage-one decision changed; refusing to mix search states")
    write_json(stage_one_path, stage_one)
    print(f"Fold {fold}: promoted {stage_one['promoted']} using inner validation only", flush=True)

    final_rows, finalist_failures = [], []
    for candidate_id in stage_one["promoted"]:
        try:
            result = train_until(
                fold_dir / "search" / candidate_id, candidates[candidate_id], train_frame, val_frame,
                protocol["max_epochs"], seed, fold, "search", protocol, protocol_hash, args,
            )
        except TrainingNumericsError:
            finalist_failures.append(candidate_id)
            continue
        final_rows.append({
            **ranking_row(result, protocol["max_epochs"], protocol),
            "checkpoint_sha256": result["checkpoint_sha256"],
        })
    if not final_rows:
        raise RuntimeError("Every promoted candidate failed numerically")
    final_rows = sorted_ranking(final_rows, protocol)
    winner = final_rows[0]
    selection = {
        "protocol_sha256": protocol_hash, "fold": fold,
        "stage_one_sha256": digest(stage_one), "final_ranking": final_rows,
        "failed_finalists": finalist_failures, "candidate": candidates[winner["candidate_id"]],
        "selected_epoch": winner["best_epoch"],
        "validation_score": winner["validation_score"], "selected_utc": utc_now(),
    }
    write_json(fold_dir / "selection.json", selection)
    print(
        f"Fold {fold}: selected {winner['candidate_id']} at epoch {winner['best_epoch']} "
        f"(validation score {winner['validation_score']:.6f})", flush=True,
    )
    return verify_selection(fold_dir, protocol, protocol_hash)


def refit_fold(task, fold, full_frame, selection, fold_dir, protocol, protocol_hash, args):
    selection_hash = digest(selection)
    completed_path = fold_dir / "completed.json"
    if completed_path.exists():
        return verify_completed_fold(task, fold, fold_dir, protocol, protocol_hash)
    if protocol["limit_train"]:
        full_frame = full_frame.iloc[:protocol["limit_train"]].reset_index(drop=True)
    epochs = selection["selected_epoch"]
    if protocol["smoke"]:
        epochs = min(epochs, protocol["smoke_refit_epoch_cap"])
    candidate = selection["candidate"]
    test_inputs = task.get_test_data(fold, include_target=False)
    test_frame = dataframe(test_inputs)
    test_ids = test_frame.material_id.tolist()
    member_manifests, member_predictions = [], []

    for member_index, seed_offset in enumerate(protocol["member_seed_offsets"]):
        seed = protocol["refit_seed_base"] + protocol["fold_seed_stride"] * fold + seed_offset
        member_dir = fold_dir / "refit" / f"member_{member_index}"
        result = train_until(
            member_dir, candidate, full_frame, None, epochs, seed, fold, "refit",
            protocol, protocol_hash, args,
            context={"selection_sha256": selection_hash, "fixed_epochs": epochs},
        )
        if result["epochs_completed"] != epochs:
            raise ValueError("Refit checkpoint epoch differs from the preselected count")
        state = torch.load(member_dir / "last.pt", map_location="cpu", weights_only=False)
        model = make_model(candidate, protocol, args.device)
        model.load_state_dict(state["state_dict"])
        normalizer = None if state["normalizer"] is None else Normalizer.from_state_dict(state["normalizer"])
        test_loader = make_loader(test_frame, protocol["batch_size"], False, torch.Generator().manual_seed(seed), args.feature_store, protocol["task_metadata"]["task_type"])
        values = predict(model, test_loader, normalizer, test_ids)
        data = {"material_ids": test_ids, "predictions": values.tolist()}
        write_json(member_dir / "predictions.json", data)
        manifest = {
            "member_index": member_index, "seed": seed, "epochs": epochs,
            "identity_sha256": result["identity_sha256"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "predictions_sha256": digest(data), "training_samples": len(full_frame),
        }
        write_json(member_dir / "completed.json", manifest)
        member_manifests.append(manifest)
        member_predictions.append(values)

    ensemble = np.mean(np.stack(member_predictions), axis=0)
    if not np.isfinite(ensemble).all():
        raise TrainingNumericsError("Ensemble predictions are not finite")
    data = {"material_ids": test_ids, "predictions": ensemble.tolist()}
    write_json(fold_dir / "predictions.json", data)
    manifest = {
        "protocol_sha256": protocol_hash, "selection_sha256": selection_hash,
        "fold": fold, "smoke": protocol["smoke"], "candidate_id": candidate["id"],
        "selected_epoch": selection["selected_epoch"], "refit_epochs": epochs,
        "members": member_manifests, "predictions_sha256": digest(data),
        "completed_utc": utc_now(),
    }
    write_json(completed_path, manifest)
    print(f"Fold {fold}: ensemble complete; outer test scores remain uncomputed", flush=True)
    return verify_completed_fold(task, fold, fold_dir, protocol, protocol_hash)


def verify_completed_fold(task, fold, fold_dir, protocol, protocol_hash):
    selection = verify_selection(fold_dir, protocol, protocol_hash)
    manifest = read_json(fold_dir / "completed.json")
    if manifest["protocol_sha256"] != protocol_hash or manifest["selection_sha256"] != digest(selection):
        raise ValueError("Completed fold no longer matches its frozen selection")
    if manifest["smoke"] != protocol["smoke"]:
        raise ValueError("Smoke/official result mismatch")
    data = read_json(fold_dir / "predictions.json")
    test_ids = list(map(str, task.get_test_data(fold, include_target=False).index))
    if data["material_ids"] != test_ids or digest(data) != manifest["predictions_sha256"]:
        raise ValueError("Completed fold prediction integrity check failed")
    if len(manifest["members"]) != len(protocol["member_seed_offsets"]):
        raise ValueError("Wrong number of ensemble members")
    expected_epochs = selection["selected_epoch"]
    if protocol["smoke"]:
        expected_epochs = min(expected_epochs, protocol["smoke_refit_epoch_cap"])
    if manifest["refit_epochs"] != expected_epochs:
        raise ValueError("Refit epoch count changed after inner validation")
    member_values = []
    for member_index, member in enumerate(manifest["members"]):
        member_dir = fold_dir / "refit" / f"member_{member_index}"
        expected_seed = protocol["refit_seed_base"] + protocol["fold_seed_stride"] * fold + protocol["member_seed_offsets"][member_index]
        if member["seed"] != expected_seed or member["epochs"] != expected_epochs:
            raise ValueError("An ensemble member differs from the predeclared seed/epoch rule")
        if file_digest(member_dir / "last.pt") != member["checkpoint_sha256"]:
            raise ValueError("A refit checkpoint was modified")
        member_data = read_json(member_dir / "predictions.json")
        if member_data["material_ids"] != test_ids or digest(member_data) != member["predictions_sha256"]:
            raise ValueError("Member prediction integrity check failed")
        values = np.asarray(member_data["predictions"], dtype=float)
        if values.shape != (len(test_ids),) or not np.isfinite(values).all():
            raise ValueError("Member predictions are invalid")
        member_values.append(values)
    averaged = np.mean(np.stack(member_values), axis=0)
    if not np.array_equal(averaged, np.asarray(data["predictions"], dtype=float)):
        raise ValueError("Ensemble does not match the declared arithmetic mean")
    return manifest


def finalize(mb, task, out_dir, protocol, protocol_hash):
    assert_numerical_repair(protocol)
    completed = [fold for fold in task.folds if (out_dir / f"fold_{fold}" / "completed.json").exists()]
    if protocol["smoke"] or set(completed) != set(task.folds):
        print(f"Completed {len(completed)}/5 folds; smoke={protocol['smoke']}. No outer test scores or submission file generated.", flush=True)
        return
    summaries, all_ids = [], []
    for fold in task.folds:
        fold_dir = out_dir / f"fold_{fold}"
        manifest = verify_completed_fold(task, fold, fold_dir, protocol, protocol_hash)
        selection = read_json(fold_dir / "selection.json")
        data = read_json(fold_dir / "predictions.json")
        all_ids.extend(data["material_ids"])
        task.record(fold, np.asarray(data["predictions"], dtype=float), params={
            "protocol_sha256": protocol_hash, "selected_candidate": selection["candidate"],
            "selected_epoch": selection["selected_epoch"], "full_training_refit": True,
            "ensemble_members": len(protocol["member_seed_offsets"]),
            "refit_seeds": [member["seed"] for member in manifest["members"]],
            "inner_validation_score": selection["validation_score"],
        })
        summaries.append({
            **manifest, "validation_selection": selection,
            "test_scores": plain(task.results[task.folds_map[fold]]["scores"]),
        })
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(map(str, task.df.index)):
        raise AssertionError("Official outer test folds do not cover every sample once")
    mb.add_metadata({"protocol": protocol, "protocol_sha256": protocol_hash})
    errors = mb.validate()
    if errors or not mb.is_valid or not mb.is_recorded:
        raise AssertionError(f"Matbench validation failed: {errors}")
    temp = out_dir / "results.pending.json.gz"
    mb.to_file(str(temp))
    restored = MatbenchBenchmark.from_file(str(temp))
    if restored.validate() or not restored.is_valid or not restored.is_recorded:
        raise AssertionError("Serialized result failed readback validation")
    temp.replace(out_dir / "results.json.gz")
    summary = {
        "task": task.dataset_name, "unit": task.metadata.unit, "protocol_sha256": protocol_hash,
        "test_samples": len(all_ids), "folds": summaries, "scores": plain(task.scores),
    }
    write_json(out_dir / "summary.json", summary)
    print("All five ensembles passed validation and readback:", flush=True)
    print(json.dumps(summary["scores"], indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("plan.json"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--phase", choices=["all", "search", "refit", "finalize"], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage-one-epochs", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--members", type=int)
    parser.add_argument("--smoke-refit-epoch-cap", type=int, default=2)
    parser.add_argument("--smoke-candidates", nargs="+")
    parser.add_argument("--limit-train", type=int, default=0)
    args = parser.parse_args()
    if args.threads < 1 or args.log_every < 1:
        parser.error("threads and log-every must be positive")
    if args.limit_train < 0 or args.limit_train == 1:
        parser.error("limit-train must be 0 or at least 2")
    overrides = (args.stage_one_epochs, args.max_epochs, args.members, args.smoke_candidates)
    if not args.smoke and (any(value is not None for value in overrides) or args.limit_train):
        parser.error("Budget/candidate overrides and limited data require --smoke")
    if args.smoke_refit_epoch_cap < 1:
        parser.error("smoke-refit-epoch-cap must be positive")
    args.folds = args.folds if args.folds is not None else ([0] if args.smoke else list(range(5)))
    if len(set(args.folds)) != len(args.folds) or not set(args.folds) <= set(range(5)):
        parser.error("folds must be unique integers from 0 to 4")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; refusing CPU fallback")
    args.output = args.output.resolve()
    args.plan = args.plan.resolve()
    args.cache_dir = args.cache_dir.resolve() if args.cache_dir else Path(__file__).resolve().parent / "cache" / args.task
    args.started_monotonic = time.perf_counter()
    return args


def check_execution(args, plan):
    declared = plan.get("execution", {})
    if declared.get("device") not in ("cpu", "cuda") or type(declared.get("threads")) is not int or declared["threads"] < 1:
        raise ValueError("Task plan must explicitly declare cpu/cuda and a positive thread count")
    if args.device not in ("cpu", "cuda"):
        raise ValueError("Execution device must be explicitly resolved to cpu or cuda")
    if not args.smoke and args.device != declared["device"]:
        raise ValueError("Execution device differs from the frozen task plan")
    if not args.smoke and torch.get_num_threads() != declared["threads"]:
        raise ValueError("Formal execution threads differ from the frozen task plan")


def build_protocol(args, task):
    repair = assert_numerical_repair()
    plan = read_json(args.plan)
    check_execution(args, plan)
    stability = training_stability_identity()
    if plan.get("training_stability") != stability or plan.get("training_stability_sha256") != digest(stability):
        raise ValueError("Task plan must declare the exact training stability identity")
    if plan.get("numerical_repair") != repair or plan.get("numerical_repair_sha256") != digest(repair):
        raise ValueError("Task plan must declare the exact active numerical repair identity")
    if plan["task"] != task.dataset_name:
        raise ValueError("Task plan does not match the selected task")
    task_type = task.metadata.task_type
    if task_type not in ("regression", "classification"):
        raise ValueError("Unsupported task type")
    task_metadata = {key: task.metadata[key] for key in ("input_type", "task_type", "target", "unit", "n_samples")}
    for key in ("input_type", "task_type", "target", "unit", "n_samples"):
        if key in plan and plan[key] != task_metadata[key]:
            raise ValueError(f"Plan {key} differs from official task metadata")
    if bool(plan["selection"]["inner_split"].get("stratify", False)) != (task_type == "classification"):
        raise ValueError("Task plan stratification must match the classification-only stratified split")
    raw_dataset_hash = None
    if plan.get("raw_dataset_sha256"):
        raw_path = Path(os.environ.get("MATMINER_DATA", "")) / f"{task.dataset_name}.json.gz"
        if not raw_path.is_file():
            raise ValueError("Set MATMINER_DATA to the directory containing the verified official dataset files")
        raw_dataset_hash = file_digest(raw_path)
        if raw_dataset_hash != plan["raw_dataset_sha256"]:
            raise ValueError("Raw dataset hash differs from the frozen task plan")
    candidates = plan["candidates"]
    candidate_ids = [candidate["id"] for candidate in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique")
    if args.smoke_candidates is not None:
        if len(set(args.smoke_candidates)) != len(args.smoke_candidates) or not set(args.smoke_candidates) <= set(candidate_ids):
            raise ValueError("Unknown or duplicate smoke candidate")
        candidates = [candidate for candidate in candidates if candidate["id"] in args.smoke_candidates]
    if len(candidates) < 2:
        raise ValueError("At least two candidates are required for continuation testing")
    for candidate in candidates:
        if Path(candidate["id"]).name != candidate["id"] or candidate["id"] in (".", ".."):
            raise ValueError("Candidate ID must be a simple directory name")
        if candidate["learning_rate"] <= 0 or not isinstance(candidate["robust"], bool) or not isinstance(candidate["embedding_trainable"], bool):
            raise ValueError("Invalid candidate settings")
        if task_type == "classification" and candidate["robust"]:
            raise ValueError("Classification uses ordinary two-logit CE, not stochastic robust classification")
    stage_one = args.stage_one_epochs if args.stage_one_epochs is not None else (2 if args.smoke else plan["selection"]["stage_one_epochs"])
    maximum = args.max_epochs if args.max_epochs is not None else (3 if args.smoke else plan["selection"]["stage_two_total_epochs"])
    members = args.members if args.members is not None else plan["refit"]["ensemble_members"]
    offsets = plan["refit"]["member_seed_offsets"]
    if not 1 <= stage_one < maximum or not 1 <= members <= len(offsets):
        raise ValueError("Require 1 <= stage-one-epochs < max-epochs and valid member count")
    if len(set(offsets)) != len(offsets):
        raise ValueError("Ensemble seed offsets must be unique")
    # Seed rules are implemented explicitly, not evaluated as arbitrary strings.
    if plan["selection"]["inner_split"]["seed_rule"] != "42 + outer_fold" or plan["selection"]["candidate_model_seed_rule"] != "1701 + 1000 * outer_fold" or plan["refit"]["seed_rule"] != "10001 + 1000 * outer_fold + member_seed_offset":
        raise ValueError("Plan seed rules differ from the implemented deterministic rules")
    promote = plan["selection"]["stage_one_promote"]
    if not 1 <= promote <= len(candidates):
        raise ValueError("Invalid number of candidates to promote")
    shared = plan["fixed_model_settings"]
    if shared["optimizer"] != "AdamW" or shared["scheduler"] != "constant_learning_rate":
        raise ValueError("Only the declared AdamW/constant-learning-rate protocol is supported")
    max_search = len(candidates) * stage_one + promote * (maximum - stage_one)
    max_refit = members * (min(maximum, args.smoke_refit_epoch_cap) if args.smoke else maximum)
    # Hashing the complete benchmark is solely an integrity operation. Test
    # labels do not enter fitting, selection, refitting, or prediction functions.
    dataset_hash = digest({
        "input_sha256": args.feature_store.input_sha256,
        "ids": list(map(str, task.df.index)), "target_name": task.metadata.target,
        "targets": task.df[task.metadata.target].tolist(),
    })
    execution = {
        "device": args.device, "precision": "float32", "amp": False,
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": "warn_only", "cudnn_deterministic": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_cuda_version": torch.version.cuda,
    }
    if args.device == "cuda":
        execution["gpu_name"] = torch.cuda.get_device_name(0)
        execution["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    return {
        "protocol_version": 5, "task": task.dataset_name, "smoke": args.smoke,
        "numerical_repair": repair, "numerical_repair_sha256": digest(repair),
        "training_stability": stability, "training_stability_sha256": digest(stability),
        "task_metadata": task_metadata,
        "selection_metric": {"name": "rocauc" if task_type == "classification" else "mae", "direction": "max" if task_type == "classification" else "min"},
        "input_transform": "element_composition_atomic_fraction_graph_v1",
        "feature_cache": args.feature_store.metadata(),
        "classification_output": {
            "positive_label": True, "class_indices": {"False": 0, "True": 1},
            "head": "two_logits", "loss": "cross_entropy",
            "prediction": "softmax_positive_probability",
            "ensemble": "arithmetic_mean_of_probabilities",
        } if task_type == "classification" else None,
        "declared_plan_sha256": digest(plan), "declared_plan": plan,
        "runner_sha256": file_digest(__file__), "dataset_sha256": dataset_hash,
        "raw_dataset_sha256": raw_dataset_hash,
        "official_splits_sha256": digest(task.validation),
        "data_hash_purpose": "Integrity only; outer test labels are excluded from optimization and selection",
        "fixed_model_settings": shared, "candidates": candidates,
        "batch_size": shared["batch_size"], "limit_train": args.limit_train,
        "validation_fraction": plan["selection"]["inner_split"]["validation_fraction"],
        "split_seed_base": 42, "search_seed_base": 1701, "refit_seed_base": 10001,
        "fold_seed_stride": 1000, "stage_one_epochs": stage_one,
        "max_epochs": maximum, "promote": promote,
        "member_seed_offsets": offsets[:members],
        "smoke_refit_epoch_cap": args.smoke_refit_epoch_cap if args.smoke else None,
        "epoch_budget_upper_bound_all_five_folds": 5 * (max_search + max_refit),
        "execution": execution, "software": versions(),
    }


def _execute(args):
    validate_existing_run_identity(args.output)
    # Configure precision before creating any network or CUDA matrix operation.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError("Another process is using this output directory") from error
    try:
        update_status(args, state="running", phase="loading_data", smoke=args.smoke, error=None)
        mb = MatbenchBenchmark(subset=[args.task], autoload=False)
        task = mb.tasks_map[args.task]
        task.load()
        args.feature_store = FeatureStore(task.df[task.metadata.input_type], args.cache_dir)
        if task.metadata.task_type == "classification":
            labels = task.df[task.metadata.target]
            if not set(labels.unique()).issubset({False, True, 0, 1}) or labels.nunique() != 2:
                raise ValueError("Expected a binary target with False=0 and True=1")
        protocol = build_protocol(args, task)
        protocol_hash = digest(protocol)
        protocol_path = args.output / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("Output directory uses a different frozen protocol; choose a new output directory")
        write_json(protocol_path, protocol)
        write_json(args.output / "invocations" / f"{time.time_ns()}.json", {
            "command": sys.argv, "threads": args.threads, "platform": platform.platform(),
            "started_utc": utc_now(), "protocol_sha256": protocol_hash,
        })
        update_status(
            args, protocol_sha256=protocol_hash,
            epoch_budget_upper_bound_all_five_folds=protocol["epoch_budget_upper_bound_all_five_folds"],
            device=args.device, precision=protocol["execution"]["precision"],
            requested_folds=args.folds, requested_phase=args.phase,
        )
        if args.phase != "finalize":
            for fold in args.folds:
                fold_dir = args.output / f"fold_{fold}"
                fold_dir.mkdir(exist_ok=True)
                full_frame, train_frame, val_frame = fold_frames(task, fold, protocol, fold_dir)
                if args.phase in ("search", "all"):
                    selection = search_fold(fold, train_frame, val_frame, fold_dir, protocol, protocol_hash, args)
                else:
                    selection = verify_selection(fold_dir, protocol, protocol_hash)
                if args.phase in ("refit", "all"):
                    refit_fold(task, fold, full_frame, selection, fold_dir, protocol, protocol_hash, args)
                update_status(args, state="running", phase="fold_phase_complete", fold=fold)
        if args.phase in ("all", "refit", "finalize"):
            update_status(args, state="running", phase="checking_all_folds")
            finalize(mb, task, args.output, protocol, protocol_hash)
        completed = [fold for fold in task.folds if (args.output / f"fold_{fold}" / "completed.json").exists()]
        update_status(
            args, state="completed", phase="invocation_complete", completed_folds=completed,
            result_available=(args.output / "results.json.gz").exists(),
        )
    except BaseException as error:
        write_json(args.output / "last_error.json", {
            "type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc(), "failed_utc": utc_now(),
        })
        update_status(args, state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def execute(args):
    with numerical_repair_scope():
        return _execute(args)


if __name__ == "__main__":
    execute(parse_args())
