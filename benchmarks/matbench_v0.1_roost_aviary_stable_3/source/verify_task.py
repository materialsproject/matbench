#!/usr/bin/env python3
"""Read-only independent audit of a completed nested RooSt tuning experiment.

No outer labels are loaded until all five ensembles and results.json.gz exist.
Saved predictions and score arithmetic must agree exactly (metrics: 1e-10).
Checkpoint replay uses fixed FP32 tolerances of 5e-5 output-unit absolute plus 1e-5
relative, allowing GPU reduction-order differences without claiming bitwise
CPU/GPU equivalence. Replay requires the original training device type. These tolerances are not configurable by this script.
Successful output is JSON on stdout; diagnostics are sent to stderr.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import aviary
import matbench
from aviary.data import Normalizer
from aviary.roost.data import collate_batch
from aviary.roost.model import Roost
from matbench.bench import MatbenchBenchmark
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from pymatgen.core import Composition, Element, Structure
from scipy.stats import rankdata
import aviary.segments as segments
import aviary.scatter as upstream_scatter

REPLAY_ATOL = 5e-5
REPLAY_RTOL = 1e-5
READ_JSON_PATHS = set()
REPAIR_FILE = Path(__file__).resolve().with_name("scatter_extrema.py")
REPAIR_ID = "aviary_grouped_extrema_native_v1"
STABILITY_FILE = Path(__file__).resolve().with_name("training_stability.py")
_ACTIVE_REPAIR_IDENTITY = None
_ACTIVE_REPAIR_CALLABLE = None


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    READ_JSON_PATHS.add(path)
    return value


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_training_stability_identity():
    """Independently bind the declared policy; do not import runner/loss behavior."""
    identity = {'changes_objective_and_optimization': True,
     'failure_policy': 'stop trial; never skip batch or sanitize non-finite values',
     'finite_guards': ['output',
                       'loss',
                       'raw_gradients',
                       'parameters_before_step',
                       'optimizer_state_before_step',
                       'parameters_after_step',
                       'optimizer_state_after_step'],
     'gradient_clipping': {'applies_to': 'all candidates, including ordinary L1 and classification CE',
                           'coefficient': 'min(1, max_norm/(global_norm+epsilon))',
                           'epsilon': 1e-06,
                           'max_norm': 1.0,
                           'norm_dtype': 'float64',
                           'norm_type': 2.0,
                           'timing': 'after backward and finite raw-gradient check; before optimizer.step'},
     'policy_id': 'roost_all_tasks_sigma_floor_global_clip_v1',
     'requires_fresh_five_fold_training': True,
     'robust_l1': {'applies_to': 'all robust regression candidates; ordinary L1 and classification CE objectives unchanged',
                   'below_floor_log_std_gradient': 'zero; torch.clamp_min boundary convention',
                   'effective_log_std': 'clamp_min(raw_log_std, log(sigma_floor_normalized))',
                   'formula': 'mean(sqrt(2)*abs(mean-target)*exp(-effective_log_std)+effective_log_std)',
                   'sigma_floor_normalized': 0.001},
     'scope': 'all 13 Matbench v0.1 tasks; all search and refit trials'}
    identity["torch_version"] = str(torch.__version__)
    identity["source_sha256"] = file_sha(STABILITY_FILE)
    return identity


def check_training_stability(protocol, plan=None):
    check(protocol.get("protocol_version") == 5, "Uniform stable training requires protocol version 5")
    expected = expected_training_stability_identity()
    check(protocol.get("training_stability") == expected, "Protocol training stability identity differs")
    check(protocol.get("training_stability_sha256") == sha(expected), "Protocol training stability hash differs")
    if plan is not None:
        check(plan.get("training_stability") == expected, "Task plan training stability identity differs")
        check(plan.get("training_stability_sha256") == sha(expected), "Task plan training stability hash differs")
    return expected


def assert_saved_tensors_finite(value, label):
    if isinstance(value, torch.Tensor):
        check(bool(torch.isfinite(value).all()), f"Non-finite checkpoint tensor: {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_saved_tensors_finite(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_saved_tensors_finite(item, f"{label}[{index}]")


def check_stability_history(history):
    for row in history:
        metrics = row["training_metrics"]
        check(all(np.isfinite(value) for value in metrics.values()), "Nonfinite completed training metrics")
        check("LargestGradientNormBeforeClip" in metrics, "Training history lacks the fixed gradient-clipping diagnostic")
        check(metrics["LargestGradientNormBeforeClip"] >= 0, "Invalid gradient-clipping diagnostic")


def declared_numerical_failure(reason):
    legacy = {"Training metrics became non-finite", "Non-finite or invalid predictions",
              "Classification predictions must be probabilities"}
    labels = ("model output", "training target", "training loss", "raw_gradients",
              "parameters_before_step", "optimizer_state_before_step", "global_gradient_norm",
              "parameters_after_step", "optimizer_state_after_step")
    return reason in legacy or any(reason.startswith(f"Non-finite {label}: ") for label in labels)


def normalized_repair_identity(provenance):
    """Independent mapping: diagnostic machine paths are not scientific identity."""
    fields = ("fix_id", "changed_reductions", "unchanged_reductions", "implementation",
              "upstream_inplace_compatibility", "torch_version", "scope", "requires_new_protocol")
    identity = {key: provenance[key] for key in fields}
    for source, target in (("source", "adapter_sha256"), ("segments_source", "segments_source_sha256"),
                           ("original_scatter_source", "original_scatter_source_sha256")):
        identity[target] = provenance[source]["sha256"]
    return identity


def check_repair_identity(identity, protocol=None):
    check(identity["fix_id"] == REPAIR_ID, "Unknown numerical repair")
    check(identity["adapter_sha256"] == file_sha(REPAIR_FILE), "Numerical repair source changed")
    check(identity["segments_source_sha256"] == file_sha(segments.__file__), "Upstream segments source changed")
    check(identity["original_scatter_source_sha256"] == file_sha(upstream_scatter.__file__), "Upstream scatter source changed")
    check(identity["torch_version"] == str(torch.__version__), "Numerical repair torch version differs")
    check(identity["requires_new_protocol"] is True, "Numerical repair must use a new protocol")
    if protocol is not None:
        check(protocol.get("protocol_version") == 5, "Uniform stable training requires protocol version 5; prior results cannot be reused")
        check(protocol.get("numerical_repair") == identity, "Protocol numerical repair identity differs")
        check(protocol.get("numerical_repair_sha256") == sha(identity), "Protocol numerical repair hash differs")


def require_repair_active():
    current = segments.scatter_reduce
    check(getattr(current, "__roost_numerics_fix__", None) == REPAIR_ID, "Numerical repair is not active during checkpoint replay")
    check(Path(inspect.getsourcefile(current)).resolve() == REPAIR_FILE, "Replay uses another numerical repair implementation")
    if _ACTIVE_REPAIR_IDENTITY is not None:
        check(current is _ACTIVE_REPAIR_CALLABLE, "Numerical repair callable changed during verification")
        check_repair_identity(_ACTIVE_REPAIR_IDENTITY)


@contextlib.contextmanager
def numerical_repair_scope(protocol=None):
    """Use the separately fingerprinted adapter, never import runner behavior."""
    global _ACTIVE_REPAIR_IDENTITY, _ACTIVE_REPAIR_CALLABLE
    spec = importlib.util.spec_from_file_location("independent_v3_scatter_repair", REPAIR_FILE)
    check(spec is not None and spec.loader is not None, "Numerical repair module is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.patched_roost_scatter() as provenance:
        identity = normalized_repair_identity(provenance)
        check_repair_identity(identity, protocol)
        require_repair_active()
        # This checks runtime installation, not merely a declaration in JSON.
        values, indices = torch.tensor([100., 0.]), torch.tensor([0, 0])
        maximum = segments.scatter_reduce(values, indices, dim=0, reduce="amax")
        minimum = segments.scatter_reduce(values.flip(0), indices, dim=0, reduce="amin")
        check(maximum.tolist() == [100.] and minimum.tolist() == [0.], "Installed numerical repair failed grouped extrema diagnostic")
        _ACTIVE_REPAIR_IDENTITY, _ACTIVE_REPAIR_CALLABLE = identity, segments.scatter_reduce
        try:
            yield identity
        finally:
            try:
                require_repair_active()
            finally:
                _ACTIVE_REPAIR_IDENTITY = _ACTIVE_REPAIR_CALLABLE = None


def close(actual, expected, label, replay=False):
    atol, rtol = (REPLAY_ATOL, REPLAY_RTOL) if replay else (1e-10, 1e-10)
    check(np.allclose(actual, expected, atol=atol, rtol=rtol), f"{label}: values differ beyond atol={atol}, rtol={rtol}")


def load_checkpoint(path):
    # These are locally generated experiment artifacts; RNG state includes NumPy
    # objects, so this is intentionally not a weights-only deserialization.
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert_saved_tensors_finite(state["state_dict"], "parameters")
    # last.pt is resumable and must contain optimizer state. best.pt is the
    # intentionally lightweight validation-selected prediction checkpoint.
    if Path(path).name == "last.pt":
        check(isinstance(state.get("optimizer"), dict), "Resume checkpoint lacks optimizer state")
    if "optimizer" in state:
        assert_saved_tensors_finite(state["optimizer"], "optimizer")
    return state


def expected_identity(protocol_hash, fold, candidate, seed, kind, train_ids, val_ids, context=None):
    return {
        "protocol_sha256": protocol_hash, "fold": fold, "candidate": candidate,
        "seed": seed, "kind": kind, "training_ids_sha256": sha(train_ids),
        "validation_ids_sha256": sha(val_ids), "context": context,
    }


def check_identity(folder, identity, state=None):
    check(read(folder / "identity.json") == identity, f"{folder}: trial identity mismatch")
    if state is not None:
        check(state["identity_sha256"] == sha(identity), f"{folder}: checkpoint identity mismatch")


def check_normalizer(state, training_targets, label, classification=False):
    if classification:
        check(state is None, f"{label}: classification must not normalize labels")
        return None
    normalizer = Normalizer.from_state_dict(state)
    values = torch.tensor(training_targets.to_numpy(), dtype=torch.float32)
    check(normalizer.mean.ndim == normalizer.std.ndim == 0, f"{label}: normalizer must be scalar")
    # Aviary's third positional torch.std argument is unbiased=False, making
    # the actual statistic population std. Use an explicit equivalent here.
    close(normalizer.mean.item(), values.mean().item(), f"{label}: training mean")
    close(normalizer.std.item(), torch.std(values, correction=0).item(), f"{label}: training population std")
    return normalizer


def model_from_checkpoint(state, candidate, protocol, device):
    params = state["model_params"]
    expected = {
        "task_dict": {"target": protocol["task_metadata"]["task_type"]},
        "n_targets": [2 if protocol["task_metadata"]["task_type"] == "classification" else 1],
        "robust": candidate["robust"], "trunk_hidden": candidate["trunk_hidden"],
        "out_hidden": candidate["out_hidden"],
    }
    for key in ("elem_embedding", "elem_fea_len", "n_graph", "elem_heads", "elem_gate", "elem_msg", "cry_heads", "cry_gate", "cry_msg"):
        expected[key] = protocol["fixed_model_settings"][key]
    for key, value in expected.items():
        check(params[key] == value, f"Model parameter {key} differs from selected candidate")
    model = Roost(**{**params, "device": device}).to(device)
    model.elem_embedding.weight.requires_grad_(candidate["embedding_trainable"])
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    return model


def elemental_payload(value):
    """Independent structural projection; atomic numbers and exact fractions only."""
    composition = value.composition if isinstance(value, Structure) else Composition(value)
    fractions = composition.element_composition.fractional_composition.get_el_amt_dict()
    result = sorted([[Element(symbol).Z, float(fraction)] for symbol, fraction in fractions.items()])
    check(bool(result) and all(1 <= z <= 103 and np.isfinite(f) and f > 0 for z, f in result), "Unsupported element/fraction")
    close(sum(f for _, f in result), 1.0, "Fraction sum")
    return result


class IndependentGraphs(Dataset):
    """No training-runner import, formula rounding, labels, or observation deduplication."""
    def __init__(self, inputs):
        self.ids = list(map(str, inputs.index))
        self.graphs = []
        reusable = {}
        for value in inputs:
            payload = elemental_payload(value)
            key = json.dumps(payload)
            if key not in reusable:
                count = len(payload)
                pairs = [(i, j) for i in range(count) for j in range(count)]
                reusable[key] = (
                    torch.tensor([row[1] for row in payload], dtype=torch.float32).reshape(-1, 1),
                    torch.tensor([row[0] for row in payload], dtype=torch.long),
                    torch.tensor([i for i, _ in pairs], dtype=torch.long),
                    torch.tensor([j for _, j in pairs], dtype=torch.long),
                )
            self.graphs.append(reusable[key])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.graphs[index], [torch.zeros(1)], self.ids[index], "unused"


def check_input_cache(inputs, protocol, cache_dir):
    ids = list(map(str, inputs.index))
    input_hash = hashlib.sha256()
    payloads, by_payload, row_indices = [], {}, []
    for material_id, value in zip(ids, inputs, strict=True):
        payload = elemental_payload(value)
        input_hash.update(json.dumps({"id": material_id, "elements": payload}, sort_keys=True, allow_nan=False).encode() + b"\n")
        key = json.dumps(payload, sort_keys=True, allow_nan=False)
        if key not in by_payload:
            by_payload[key] = len(payloads)
            payloads.append(payload)
        row_indices.append(by_payload[key])
    offsets, numbers, fractions = [0], [], []
    for payload in payloads:
        numbers.extend(z for z, _ in payload)
        fractions.extend(f for _, f in payload)
        offsets.append(len(numbers))
    expected = {"ids": np.asarray(ids), "row_indices": np.asarray(row_indices, dtype=np.int64),
                "offsets": np.asarray(offsets, dtype=np.int64), "atomic_numbers": np.asarray(numbers, dtype=np.int64),
                "atomic_fractions": np.asarray(fractions, dtype=np.float64)}
    cache = Path(cache_dir) / (input_hash.hexdigest() + ".npz")
    check(cache.is_file(), "Frozen label-free feature cache is missing")
    with np.load(cache, allow_pickle=False) as stored:
        check(set(stored.files) == set(expected), "Cache has extra/missing arrays, potentially labels")
        for key in expected:
            check(np.array_equal(stored[key], expected[key]), f"Independent feature cache differs: {key}")
    metadata = {"schema": "element_graph_v1", "input_sha256": input_hash.hexdigest(),
                "n_samples": len(ids), "n_unique_compositions": len(payloads), "elements": sorted(set(numbers)),
                "npz_sha256": file_sha(cache)}
    check(metadata == protocol["feature_cache"], "Feature cache fingerprint/metadata differs")
    return metadata


@torch.no_grad()
def forward(model, normalizer, inputs, batch_size, device):
    require_repair_active()
    loader = DataLoader(IndependentGraphs(inputs), batch_size=batch_size, shuffle=False,
                        drop_last=False, num_workers=0, collate_fn=collate_batch)
    values, material_ids = [], []
    classification = model.task_dict["target"] == "classification"
    for tensors, _targets, ids, _unused in loader:
        output = model(*(tensor.to(device) for tensor in tensors))[0]
        check(output.ndim == 2, "Invalid model output rank")
        if classification:
            check(output.shape[1] == 2 and normalizer is None, "Classification must use two logits and no normalizer")
            values.append(torch.softmax(output, dim=1)[:, 1].cpu().numpy())
        else:
            values.append(normalizer.denorm(output[:, 0].cpu()).numpy())
        material_ids.extend(map(str, ids))
    check(material_ids == list(map(str, inputs.index)), "Replay changed sample order")
    result = np.concatenate(values).astype(float)
    check_predictions(result, len(inputs), classification)
    return result


def check_predictions(predictions, count, classification):
    check(predictions.shape == (count,) and np.isfinite(predictions).all(), "Invalid predictions")
    if classification:
        check(((predictions >= 0) & (predictions <= 1)).all(), "Classification values must be P(True), not logits")


def independent_scores(targets, predictions, classification):
    y, p = np.asarray(targets), np.asarray(predictions, dtype=float)
    check_predictions(p, len(y), classification)
    if classification:
        check(set(np.unique(y)) == {0, 1}, "Classification requires both binary classes")
        positive = y.astype(bool)
        n_pos, n_neg = int(positive.sum()), int((~positive).sum())
        # Mann-Whitney rank statistic handles tied probabilities independently
        # from sklearn's ROC integration used by Matbench and the training runner.
        auc = (rankdata(p, method="average")[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        labels = p > 0.5
        tp, tn = int((labels & positive).sum()), int((~labels & ~positive).sum())
        fp, fn = int((labels & ~positive).sum()), int((~labels & positive).sum())
        return {"rocauc": float(auc), "accuracy": float((labels == positive).mean()),
                "balanced_accuracy": float((tp / n_pos + tn / n_neg) / 2),
                "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0}
    errors = p - y.astype(float)
    mask = np.abs(y) > 1e-5
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
            "max_error": float(np.abs(errors).max()), "mape": float(np.abs(errors[mask] / y[mask]).mean())}


def validation_score(targets, predictions, protocol):
    name = protocol["selection_metric"]["name"]
    return independent_scores(targets, predictions, name == "rocauc")[name]


def check_validation_replay(targets, replay, selected_score, protocol):
    score = validation_score(targets, replay, protocol)
    if protocol["selection_metric"]["name"] == "rocauc":
        # AUC is discontinuous for near-tied FP32 probabilities. Bound possible
        # rank changes by cross-class pairs whose intervals actually overlap;
        # do not apply a blanket larger metric tolerance.
        p, y = np.asarray(replay), np.asarray(targets, dtype=bool)
        eps = REPLAY_ATOL + REPLAY_RTOL * np.abs(p)
        low, high = np.sort((p - eps)[~y]), np.sort((p + eps)[~y])
        overlapping = np.searchsorted(low, (p + eps)[y], side="right") - np.searchsorted(high, (p - eps)[y], side="left")
        bound = float(overlapping.sum() / (int(y.sum()) * int((~y).sum())))
        check(abs(score - selected_score) <= bound + 1e-10, "Selected search replay AUC differs beyond FP32 rank-ambiguity bound")
        return score, bound
    close(score, selected_score, "Best search checkpoint replay score", replay=True)
    return score, None


def rank_history(candidate_id, history, epochs, protocol):
    prefix = history[:epochs]
    check(len(prefix) == epochs, f"{candidate_id}: insufficient epochs for ranking")
    check([row["epoch"] for row in prefix] == list(range(1, epochs + 1)), f"{candidate_id}: noncontiguous history")
    maes = np.asarray([row["validation_score"] for row in prefix], dtype=float)
    check(np.isfinite(maes).all(), f"{candidate_id}: invalid validation metrics")
    direction = -1 if protocol["selection_metric"]["direction"] == "max" else 1
    best = int(np.argmin(direction * maes))
    for i, row in enumerate(prefix):
        best_so_far = int(np.argmin(direction * maes[:i + 1]))
        check(row["best_epoch"] == best_so_far + 1, f"{candidate_id}: recorded best epoch mismatch")
        close(row["best_validation_score"], maes[best_so_far], f"{candidate_id}: recorded best score")
    return {
        "candidate_id": candidate_id, "validation_score": float(maes[best]),
        "best_epoch": best + 1, "through_epoch": epochs, "history_sha256": sha(prefix),
    }


def audit_selection(folder, fold, protocol, protocol_hash, train_ids, val_ids, outer_inputs, outer_targets, device):
    candidates = {row["id"]: row for row in protocol["candidates"]}
    order = {key: i for i, key in enumerate(candidates)}
    classification = protocol["task_metadata"]["task_type"] == "classification"
    sort_key = lambda row: ((-1 if classification else 1) * row["validation_score"], order[row["candidate_id"]])
    seed = protocol["search_seed_base"] + protocol["fold_seed_stride"] * fold
    stage_one = read(folder / "stage_one.json")
    selection = read(folder / "selection.json")
    check(stage_one["protocol_sha256"] == selection["protocol_sha256"] == protocol_hash, "Selection protocol differs")
    check(stage_one["fold"] == selection["fold"] == fold, "Selection fold number differs")
    check(selection["stage_one_sha256"] == sha(stage_one), "Stage-one decision changed after promotion")
    histories, first_ranking, early_failures = {}, [], []
    for candidate_id, candidate in candidates.items():
        trial = folder / "search" / candidate_id
        identity = expected_identity(protocol_hash, fold, candidate, seed, "search", train_ids, val_ids)
        check_identity(trial, identity)
        history = read(trial / "history.json") if (trial / "history.json").exists() else []
        histories[candidate_id] = history
        if (trial / "failed.json").exists():
            failure = read(trial / "failed.json")
            check(failure["identity_sha256"] == sha(identity), "Failed-candidate identity mismatch")
            check(failure["last_completed_epoch"] == len(history), "Failed-candidate epoch mismatch")
            check(declared_numerical_failure(failure["reason"]), "Undeclared failure type")
            check(len(history) < protocol["max_epochs"], "Completed finalist marked as a failure")
        check(all(np.isfinite(row["seconds"]) and row["seconds"] >= 0 and row["learning_rate"] == candidate["learning_rate"] for row in history), "Invalid timing/learning-rate history")
        check_stability_history(history)
        if len(history) < protocol["stage_one_epochs"]:
            check((trial / "failed.json").exists(), f"{candidate_id}: unfinished trial without numerical-failure record")
            early_failures.append(candidate_id)
            continue
        state = load_checkpoint(trial / "last.pt")
        check_identity(trial, identity, state)
        check(state["history"] == history, f"{candidate_id}: checkpoint/history mismatch")
        check(state["epoch"] == len(history), f"{candidate_id}: checkpoint epoch mismatch")
        check_normalizer(state["normalizer"], outer_targets.loc[train_ids], candidate_id, classification)
        first_ranking.append(rank_history(candidate_id, history, protocol["stage_one_epochs"], protocol))
    first_ranking.sort(key=sort_key)
    check(len(first_ranking) >= protocol["promote"], "Too few successful stage-one candidates")
    check(first_ranking == stage_one["ranking"], "Stage-one ranking is not the independent first-100-epoch ranking")
    check(early_failures == stage_one["failed_candidates"], "Stage-one failures differ")
    promoted = [row["candidate_id"] for row in first_ranking[:protocol["promote"]]]
    check(stage_one["promoted"] == promoted, "Top-two promotion differs")
    final_ranking, late_failures = [], []
    for candidate_id in promoted:
        trial = folder / "search" / candidate_id
        if (trial / "failed.json").exists():
            late_failures.append(candidate_id)
            continue
        check(len(histories[candidate_id]) == protocol["max_epochs"], "Finalist did not complete exactly the fixed budget")
        final_ranking.append({
            **rank_history(candidate_id, histories[candidate_id], protocol["max_epochs"], protocol),
            "checkpoint_sha256": file_sha(trial / "last.pt"),
        })
    for candidate_id, history in histories.items():
        if candidate_id not in promoted and candidate_id not in early_failures:
            check(len(history) == protocol["stage_one_epochs"], "Unpromoted candidate received additional epochs")
    final_ranking.sort(key=sort_key)
    check(final_ranking and final_ranking == selection["final_ranking"], "Final selection ranking differs")
    check(late_failures == selection["failed_finalists"], "Finalist failure accounting differs")
    winner = final_ranking[0]
    selected = candidates[winner["candidate_id"]]
    check(selection["candidate"] == selected, "Selected configuration is not the validation winner")
    check(selection["selected_epoch"] == winner["best_epoch"], "Selected epoch is not the earliest validation minimum")
    close(selection["validation_score"], winner["validation_score"], "Selected validation score")
    best = load_checkpoint(folder / "search" / selected["id"] / "best.pt")
    identity = expected_identity(protocol_hash, fold, selected, seed, "search", train_ids, val_ids)
    check(best["identity_sha256"] == sha(identity) and best["epoch"] == winner["best_epoch"], "Best search checkpoint identity/epoch differs")
    close(best["validation_score"], winner["validation_score"], "Best search checkpoint validation score")
    normalizer = check_normalizer(best["normalizer"], outer_targets.loc[train_ids], "selected search", classification)
    model = model_from_checkpoint(best, selected, protocol, device)
    replay = forward(model, normalizer, outer_inputs.loc[val_ids], protocol["batch_size"], device)
    replay_score, auc_rank_bound = check_validation_replay(outer_targets.loc[val_ids], replay, selection["validation_score"], protocol)
    return selection, {
        "promoted": promoted, "selected_candidate": selected["id"],
        "selected_epoch": winner["best_epoch"], "validation_score": selection["validation_score"],
        "replayed_validation_score": replay_score, "auc_replay_rank_ambiguity_bound": auc_rank_bound,
        "early_failed_candidates": early_failures, "failed_finalists": late_failures,
    }


def _audit_with_repair(run_dir, runner, plan_path, device, cache_dir=None):
    READ_JSON_PATHS.clear()
    check((run_dir / "results.json.gz").is_file(), "No final results.json.gz; refusing premature scoring")
    for fold in range(5):
        check((run_dir / f"fold_{fold}" / "completed.json").is_file(), f"Fold {fold} is incomplete")
    protocol = read(run_dir / "protocol.json")
    require_repair_active()
    check_repair_identity(protocol["numerical_repair"], protocol)
    check_training_stability(protocol)
    protocol_hash = sha(protocol)
    check(not protocol["smoke"] and protocol["limit_train"] == 0, "Smoke or limited-data run is not a formal result")
    task_name = protocol["task"]
    classification = protocol["task_metadata"]["task_type"] == "classification"
    expected_metric = {"name": "rocauc", "direction": "max"} if classification else {"name": "mae", "direction": "min"}
    check(protocol["selection_metric"] == expected_metric, "Incorrect selection metric")
    check(protocol["input_transform"] == "element_composition_atomic_fraction_graph_v1", "Unexpected input transform")
    check(device == protocol["execution"]["device"], "Replay device differs from frozen training device")
    check(protocol["runner_sha256"] == file_sha(runner), "Runner source differs from frozen run")
    plan = read(plan_path)
    check_training_stability(protocol, plan)
    check(protocol["execution"]["device"] == plan["execution"]["device"], "Execution device differs from task plan")
    check(protocol["execution"]["threads"] == plan["execution"]["threads"], "Execution threads differ from task plan")
    check(torch.get_num_threads() == protocol["execution"]["threads"], "Replay thread count differs from frozen training execution")
    check(plan.get("numerical_repair") == protocol["numerical_repair"], "Task plan numerical repair identity differs")
    check(plan.get("numerical_repair_sha256") == protocol["numerical_repair_sha256"], "Task plan numerical repair hash differs")
    check(protocol["declared_plan"] == plan and protocol["declared_plan_sha256"] == sha(plan), "Declared plan changed")
    check(protocol["candidates"] == plan["candidates"], "Candidate list changed")
    check(protocol["fixed_model_settings"] == plan["fixed_model_settings"], "Fixed model settings differ from plan")
    check(protocol["batch_size"] == plan["fixed_model_settings"]["batch_size"], "Batch size differs from plan")
    check(protocol["validation_fraction"] == plan["selection"]["inner_split"]["validation_fraction"] == 0.1, "Validation fraction differs")
    check([protocol[key] for key in ("split_seed_base", "search_seed_base", "refit_seed_base", "fold_seed_stride")] == [42, 1701, 10001, 1000], "Frozen seed rules differ")
    check(len(protocol["candidates"]) == (5 if classification else 6) and protocol["stage_one_epochs"] == 100 and protocol["max_epochs"] == 250 and protocol["promote"] == 2, "Not the declared candidate/100/250-epoch budget")
    check(plan["selection"]["inner_split"].get("stratify", False) == classification, "Inner-split stratification declaration differs")
    if classification:
        check(all(not c["robust"] for c in protocol["candidates"]), "Classification must use ordinary CE")
        check(protocol["classification_output"] == {"positive_label": True, "class_indices": {"False": 0, "True": 1}, "head": "two_logits", "loss": "cross_entropy", "prediction": "softmax_positive_probability", "ensemble": "arithmetic_mean_of_probabilities"}, "Classification semantics differ")
    else:
        check(protocol["classification_output"] is None, "Regression has classification settings")
    check(protocol["member_seed_offsets"] == [0, 101, 211], "Not the declared three-member ensemble")
    check(protocol["epoch_budget_upper_bound_all_five_folds"] == (7750 if classification else 8250), "Epoch budget differs")
    execution = protocol["execution"]
    check(execution["precision"] == "float32" and not execution["amp"], "Unexpected numerical precision")
    check(not execution["cuda_matmul_tf32"] and not execution["cudnn_tf32"], "Training used undeclared TF32")
    raw_path = Path(os.environ.get("MATMINER_DATA", "")) / f"{task_name}.json.gz"
    check(raw_path.is_file(), "Verified raw dataset is unavailable; set MATMINER_DATA")
    raw_hash = file_sha(raw_path)
    check(raw_hash == plan["raw_dataset_sha256"] == protocol["raw_dataset_sha256"], "Raw dataset bytes changed")
    for name, module in (("aviary", aviary), ("matbench", matbench)):
        source = protocol["software"]["sources"][name]
        root = Path(module.__file__).parent
        files = {str(path.relative_to(root)): file_sha(path) for path in sorted(root.rglob("*.py"))}
        if name == "aviary":
            files["embeddings/element/matscholar200.json"] = file_sha(root / "embeddings/element/matscholar200.json")
        check(files == source["files"] and sha(files) == source["source_sha256"], f"{name} source fingerprint differs")

    reference = MatbenchBenchmark(subset=[task_name], autoload=False)
    task = reference.tasks_map[task_name]
    task.load()
    check(protocol["task_metadata"] == {key: task.metadata[key] for key in ("input_type", "task_type", "target", "unit", "n_samples")}, "Official task metadata differs")
    n_samples = task.metadata.n_samples
    cache_dir = cache_dir or runner.parent / "cache" / task_name
    cache = check_input_cache(task.df[task.metadata.input_type], protocol, cache_dir)
    data_hash = sha({"input_sha256": cache["input_sha256"], "ids": list(map(str, task.df.index)),
                     "target_name": task.metadata.target, "targets": task.df[task.metadata.target].tolist()})
    check(data_hash == protocol["dataset_sha256"], "Dataset fingerprint differs")
    check(sha(task.validation) == protocol["official_splits_sha256"], "Official split fingerprint differs")
    check(len(task.df) == n_samples, "Unexpected dataset size")
    saved = MatbenchBenchmark.from_file(str(run_dir / "results.json.gz"))
    check(not saved.validate() and saved.is_valid and saved.is_recorded, "Matbench readback validation failed")
    check(set(saved.tasks_map) == {task_name}, "Unexpected tasks in result")
    check(saved.user_metadata["protocol"] == protocol and saved.user_metadata["protocol_sha256"] == protocol_hash, "Result protocol differs")
    recorded = saved.tasks_map[task_name]
    reports, all_test_ids, all_truth, all_predictions = [], [], [], []
    for fold in range(5):
        folder = run_dir / f"fold_{fold}"
        split, manifest = read(folder / "split.json"), read(folder / "completed.json")
        outer_inputs, outer_targets = task.get_train_and_val_data(fold)
        test_inputs, test_targets = task.get_test_data(fold, include_target=True)
        outer_ids, test_ids = list(map(str, outer_inputs.index)), list(map(str, test_inputs.index))
        check(split["outer_training_ids"] == outer_ids and split["outer_test_ids"] == test_ids, "Official partition/order differs")
        train_ids, val_ids = split["inner_training_ids"], split["inner_validation_ids"]
        check(len(train_ids) == len(set(train_ids)) and len(val_ids) == len(set(val_ids)), "Duplicate inner IDs")
        check(not set(train_ids) & set(val_ids), "Inner training/validation overlap")
        check((set(train_ids) | set(val_ids)) == set(outer_ids), "Incomplete inner partition")
        check(not set(outer_ids) & set(test_ids), "Outer training/test overlap")
        seed = protocol["split_seed_base"] + fold
        indices_train, indices_val = train_test_split(np.arange(len(outer_ids)), test_size=protocol["validation_fraction"], random_state=seed, shuffle=True, stratify=outer_targets.to_numpy() if classification else None)
        check(train_ids == [outer_ids[i] for i in indices_train] and val_ids == [outer_ids[i] for i in indices_val], "Seeded inner split differs")
        check(split["seed"] == seed, "Split seed differs")
        selection, selection_report = audit_selection(folder, fold, protocol, protocol_hash, train_ids, val_ids, outer_inputs, outer_targets, device)
        selection_hash = sha(selection)
        check(manifest["protocol_sha256"] == protocol_hash and manifest["selection_sha256"] == selection_hash, "Completed fold identity differs")
        check(not manifest["smoke"] and manifest["fold"] == fold, "Completed fold is invalid")
        epochs = selection["selected_epoch"]
        check(manifest["selected_epoch"] == manifest["refit_epochs"] == epochs, "Refit epoch differs from inner selection")
        check(manifest["candidate_id"] == selection["candidate"]["id"], "Refit candidate differs")
        check(len(manifest["members"]) == 3, "Wrong ensemble size")
        members, member_reports = [], []
        for index, offset in enumerate(protocol["member_seed_offsets"]):
            member_dir = folder / "refit" / f"member_{index}"
            member = manifest["members"][index]
            check(read(member_dir / "completed.json") == member, "Member manifest differs")
            seed = protocol["refit_seed_base"] + protocol["fold_seed_stride"] * fold + offset
            check(member["seed"] == seed and member["epochs"] == epochs and member["member_index"] == index, "Refit seed/member/epoch differs")
            check(member["training_samples"] == len(outer_ids), "Refit did not use all outer-training samples")
            check(file_sha(member_dir / "last.pt") == member["checkpoint_sha256"], "Refit checkpoint changed")
            state = load_checkpoint(member_dir / "last.pt")
            identity = expected_identity(protocol_hash, fold, selection["candidate"], seed, "refit", outer_ids, [], {"selection_sha256": selection_hash, "fixed_epochs": epochs})
            check_identity(member_dir, identity, state)
            check(member["identity_sha256"] == sha(identity), "Refit manifest identity differs")
            history = read(member_dir / "history.json")
            check(history == state["history"] and state["epoch"] == epochs, "Refit checkpoint/history epoch mismatch")
            check([row["epoch"] for row in history] == list(range(1, epochs + 1)), "Incomplete refit history")
            check_stability_history(history)
            check(state["best_epoch"] is None and state["best_validation_score"] is None, "Refit incorrectly selected a validation checkpoint")
            check(all(row["validation_score"] is None for row in history), "Refit used validation labels")
            check(all(row["best_epoch"] is None and row["best_validation_score"] is None for row in history), "Refit history contains validation selection")
            normalizer = check_normalizer(state["normalizer"], outer_targets, f"fold {fold}/member {index}", classification)
            data = read(member_dir / "predictions.json")
            check(data["material_ids"] == test_ids and sha(data) == member["predictions_sha256"], "Member predictions/IDs changed")
            predictions = np.asarray(data["predictions"], dtype=float)
            check_predictions(predictions, len(test_ids), classification)
            model = model_from_checkpoint(state, selection["candidate"], protocol, device)
            replay = forward(model, normalizer, test_inputs, protocol["batch_size"], device)
            close(replay, predictions, f"Fold {fold}/member {index} checkpoint replay", replay=True)
            members.append(predictions)
            member_reports.append({"member": index, "seed": seed, "epochs": epochs, "replay_max_abs_difference": float(np.max(np.abs(replay - predictions)))})
            del model
        ensemble = np.mean(np.stack(members), axis=0)
        ensemble_data = read(folder / "predictions.json")
        check(ensemble_data["material_ids"] == test_ids and sha(ensemble_data) == manifest["predictions_sha256"], "Ensemble IDs/hash differ")
        check(np.array_equal(ensemble, np.asarray(ensemble_data["predictions"], dtype=float)), "Ensemble is not the exact arithmetic mean")
        stored = recorded.results[task.folds_map[fold]]
        check(set(stored["data"]) == set(test_ids), "Submission test IDs differ")
        check(np.array_equal(ensemble, np.asarray([stored["data"][key] for key in test_ids])), "Submission predictions differ from ensemble")
        check(stored["parameters"]["selected_candidate"] == selection["candidate"] and stored["parameters"]["selected_epoch"] == epochs, "Submission selected model differs")
        check(stored["parameters"]["protocol_sha256"] == protocol_hash and stored["parameters"]["full_training_refit"] is True and stored["parameters"]["ensemble_members"] == 3, "Submission protocol/refit differs")
        check(stored["parameters"]["refit_seeds"] == [member["seed"] for member in manifest["members"]], "Submission refit seeds differ")
        close(stored["parameters"]["inner_validation_score"], selection["validation_score"], "Submission inner score")
        scores = independent_scores(test_targets.to_numpy(), ensemble, classification)
        check(set(stored["scores"]) == set(scores), "Official score fields differ")
        for name, value in scores.items():
            close(stored["scores"][name], value, f"Independent fold {name}")
        all_test_ids.extend(test_ids)
        all_truth.extend(test_targets.tolist())
        all_predictions.extend(ensemble.tolist())
        reports.append({"fold": fold, **selection_report, "outer_train_samples": len(outer_ids), "test_samples": len(test_ids), "test_scores": scores, "members": member_reports, "checks_passed": True})
    check(len(all_test_ids) == len(set(all_test_ids)) == n_samples and set(all_test_ids) == set(map(str, task.df.index)), "Incomplete or repeated outer-test coverage")
    for metric in reports[0]["test_scores"]:
        values = [report["test_scores"][metric] for report in reports]
        for operation in ("mean", "std", "min", "max"):
            close(recorded.scores[metric][operation], getattr(np, operation)(values), f"Aggregate {metric}/{operation}")
    summary = read(run_dir / "summary.json")
    check(summary["task"] == task_name and summary["protocol_sha256"] == protocol_hash and summary["test_samples"] == n_samples, "Summary identity/count differs")
    check(summary["scores"] == recorded.scores, "Summary scores differ from verified Matbench scores")
    check(len(summary["folds"]) == 5, "Summary has wrong fold count")
    for fold, row in enumerate(summary["folds"]):
        manifest = read(run_dir / f"fold_{fold}" / "completed.json")
        check({key: value for key, value in row.items() if key not in ("validation_selection", "test_scores")} == manifest, "Summary fold manifest differs")
        check(row["validation_selection"] == read(run_dir / f"fold_{fold}" / "selection.json"), "Summary selection differs")
        check(row["test_scores"] == recorded.results[task.folds_map[fold]]["scores"], "Summary fold scores differ")
    return {
        "status": "passed", "task": task_name, "task_metadata": protocol["task_metadata"],
        "verified_utc": datetime.now(timezone.utc).isoformat(), "verification_device": device,
        "protocol_sha256": protocol_hash, "runner_sha256": protocol["runner_sha256"],
        "verifier_sha256": file_sha(__file__), "declared_plan_sha256": sha(plan),
        "protocol_version": 5, "numerical_repair": protocol["numerical_repair"],
        "numerical_repair_sha256": protocol["numerical_repair_sha256"],
        "training_stability": protocol["training_stability"],
        "training_stability_sha256": protocol["training_stability_sha256"],
        "plan_file_sha256": file_sha(plan_path), "results_sha256": file_sha(run_dir / "results.json.gz"),
        "input_sha256": cache["input_sha256"], "feature_cache_sha256": cache["npz_sha256"],
        "raw_dataset_sha256": raw_hash,
        "dataset_sha256": data_hash, "official_splits_sha256": sha(task.validation),
        "test_samples": len(all_test_ids), "folds": reports, "scores": dict(recorded.scores),
        "pooled_scores": independent_scores(all_truth, all_predictions, classification),
        "checkpoint_replay_tolerance": {"absolute": REPLAY_ATOL, "relative": REPLAY_RTOL,
            "units": "probability" if classification else task.metadata.unit,
            "auc": "Only near-tied opposite-class FP32 probability intervals may reorder; selected-score bound reported per fold"},
        "artifact_sha256": {str(path.relative_to(run_dir)): file_sha(path) for path in sorted(READ_JSON_PATHS) if path.is_relative_to(run_dir)},
        "checks": ["uniform objective/clipping/finite-guard policy and source identity", "finite saved parameters and optimizer states", "fixed numerical repair identity and active patched forward replay", "frozen plan/source/data/split identity", "structure-to-elemental-fraction projection and label-free cache",
            "official nonoverlapping seeded partitions; classification stratification", "first-100-epoch top-two promotion",
            "250-epoch validation-only configuration/epoch selection", "all-outer-training refit with three declared seeds",
            "training-only population normalizers; none for classification", "selected-search and all 15 refit-checkpoint forward replays",
            "positive-class probability semantics for classification", "exact ensemble/submission prediction identity",
            "all official samples scored once", "independent rank-based ROC AUC or regression metrics and Matbench readback"],
    }


def audit(run_dir, runner, plan_path, device, cache_dir=None):
    # Reject incomplete/legacy output before loading any official labels or
    # installing an adapter. Every task must be trained afresh in five folds.
    check((run_dir / "results.json.gz").is_file(), "No final results.json.gz; refusing premature scoring")
    for fold in range(5):
        check((run_dir / f"fold_{fold}" / "completed.json").is_file(), f"Fold {fold} is incomplete")
    protocol = read(run_dir / "protocol.json")
    check(protocol.get("protocol_version") == 5, "Uniform stable training requires protocol version 5; prior results cannot be reused")
    check_training_stability(protocol, read(plan_path))
    with numerical_repair_scope(protocol):
        return _audit_with_repair(run_dir, runner, plan_path, device, cache_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=Path(__file__).with_name("run_task.py"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.device == "auto":
        args.device = read(args.run_dir / "protocol.json")["execution"]["device"]
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    for handler in logging.getLogger("matbench").handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(sys.stderr)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with contextlib.redirect_stdout(sys.stderr):
        report = audit(args.run_dir.resolve(), args.runner.resolve(), args.plan.resolve(), args.device, args.cache_dir.resolve() if args.cache_dir else None)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
