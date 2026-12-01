"""CPU-only synthetic checks; no new official training or test scoring."""
import copy
import importlib.util
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure

SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("all_tasks_v3_runner_tests", SOURCE / "run_task.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def same(case, left, right):
    if torch.is_tensor(left):
        case.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        case.assertEqual(set(left), set(right))
        for key in left:
            same(case, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        case.assertEqual(len(left), len(right))
        for first, second in zip(left, right, strict=True):
            same(case, first, second)
    else:
        case.assertEqual(left, right)


def fixture(task_type, *, robust=None):
    formulas = ["NaCl", "Fe2O3", "SiO2", "Al2O3", "TiO2", "LiFePO4"]
    inputs = pd.Series([formulas[index % 6] for index in range(35)], index=[f"sample-{index}" for index in range(35)])
    targets = pd.Series([index % 2 if task_type == "classification" else 0.1 + index % 7 for index in range(32)], index=inputs.index[:32])
    frame = runner.dataframe(inputs.iloc[:32], targets)
    shared = {
        "elem_embedding": "matscholar200", "elem_fea_len": 8, "n_graph": 1,
        "elem_heads": 1, "elem_gate": [16], "elem_msg": [16], "cry_heads": 1,
        "cry_gate": [16], "cry_msg": [16], "optimizer": "AdamW", "weight_decay": 1e-6,
    }
    candidate = {
        "id": "tiny", "trunk_hidden": [16], "out_hidden": [8],
        "robust": task_type == "regression" if robust is None else robust, "learning_rate": 3e-4,
        "embedding_trainable": True,
    }
    protocol = {
        "protocol_version": 5,
        "numerical_repair": runner.numerical_repair_identity(),
        "numerical_repair_sha256": runner.digest(runner.numerical_repair_identity()),
        "training_stability": runner.training_stability_identity(),
        "training_stability_sha256": runner.digest(runner.training_stability_identity()),
        "runner_sha256": runner.file_digest(runner.__file__),
        "task_metadata": {"task_type": task_type}, "fixed_model_settings": shared,
        "selection_metric": {"name": "rocauc" if task_type == "classification" else "mae", "direction": "max" if task_type == "classification" else "min"},
        "batch_size": 7, "stage_one_epochs": 2,
        "candidates": [candidate, {**candidate, "id": "tiny_frozen", "embedding_trainable": False}],
        "validation_fraction": 0.25, "limit_train": 0, "split_seed_base": 42,
        "search_seed_base": 1701, "refit_seed_base": 10001, "fold_seed_stride": 1000,
        "max_epochs": 3, "promote": 2, "member_seed_offsets": [0, 101, 211],
        "smoke": True, "smoke_refit_epoch_cap": 2,
    }
    args = SimpleNamespace(device="cpu", log_every=100, feature_store=runner.FeatureStore(inputs))
    return inputs, targets, frame, candidate, protocol, args


class FakeTask:
    folds = list(range(5))

    def __init__(self, inputs, targets):
        self.inputs, self.targets = inputs, targets

    def get_train_and_val_data(self, fold):
        return self.inputs.iloc[:32], self.targets

    def get_test_data(self, fold, include_target=False):
        if include_target:
            raise AssertionError("Outer target access is forbidden during smoke")
        return self.inputs.iloc[32:]

    def record(self, *args, **kwargs):
        raise AssertionError("Smoke must not score outer predictions")


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def setUp(self):
        scope = runner.numerical_repair_scope()
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_structure_conversion_preserves_rows_and_occupancy(self):
        first = Structure(Lattice.cubic(3), [{"Fe": 0.5, "Co": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        second = first.copy()
        second.scale_lattice(90)
        payload = runner.composition_payload(first)
        self.assertEqual(payload, [[8, 0.5], [26, 0.25], [27, 0.25]])
        inputs = pd.Series([first, second, "Fe0.5Co0.5O"], index=["polymorph-a", "polymorph-b", "formula"])
        with tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
            store = runner.FeatureStore(inputs, temp)
            self.assertEqual(len(store.ids), 3)
            self.assertEqual(len(store.payloads), 1)
            self.assertEqual(store.graph("polymorph-a")[1].tolist(), [8, 26, 27])
            before = store.graph("polymorph-a")
            with patch.object(runner, "composition_payload", side_effect=AssertionError("Repeated parsing")):
                for _ in range(5):
                    self.assertIs(before, store.graph("polymorph-b"))
            restored = runner.FeatureStore(inputs, temp)
            self.assertEqual(store.metadata(), restored.metadata())

    def test_classification_and_regression_resume_are_identical(self):
        for task_type, robust in (("classification", False), ("regression", True), ("regression", False)):
            with self.subTest(task_type=task_type, robust=robust), tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
                _, _, frame, candidate, protocol, args = fixture(task_type, robust=robust)
                root = Path(temp)
                train, validation = frame.iloc[:24], frame.iloc[24:]
                def fit(name, epochs):
                    return runner.train_until(root / name, candidate, train, validation, epochs, 23, 0, "search", protocol, runner.digest(protocol), args)
                fit("continuous", 4)
                fit("resumed", 2)
                fit("resumed", 4)
                first = torch.load(root / "continuous/last.pt", weights_only=False)
                second = torch.load(root / "resumed/last.pt", weights_only=False)
                for field in ("state_dict", "optimizer", "scheduler", "normalizer", "random_state", "best_epoch", "best_validation_score"):
                    same(self, first[field], second[field])
                for state in (first, second):
                    state["history"] = [{key: value for key, value in row.items() if key != "seconds"} for row in state["history"]]
                same(self, first["history"], second["history"])
                if task_type == "classification":
                    self.assertIsNone(first["normalizer"])
                    self.assertEqual(first["best_validation_score"], max(row["validation_score"] for row in first["history"]))
                else:
                    self.assertEqual(first["normalizer"]["mean"], torch.tensor(train.target.to_numpy(), dtype=torch.float32).mean())

    def test_complete_training_refit_resume_and_prediction_replay(self):
        for task_type, robust in (("classification", False), ("regression", True), ("regression", False)):
            with self.subTest(task_type=task_type, robust=robust), tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
                _, _, frame, candidate, protocol, args = fixture(task_type, robust=robust)
                root = Path(temp)
                def fit(name, epochs):
                    return runner.train_until(root / name, candidate, frame, None, epochs, 101, 0,
                                              "refit", protocol, runner.digest(protocol), args)
                fit("continuous", 3)
                fit("resumed", 1)
                fit("resumed", 3)
                first = torch.load(root / "continuous/last.pt", weights_only=False)
                second = torch.load(root / "resumed/last.pt", weights_only=False)
                for field in ("state_dict", "optimizer", "scheduler", "normalizer", "random_state"):
                    same(self, first[field], second[field])
                predictions = []
                for state in (first, second):
                    model = runner.make_model(candidate, protocol, "cpu")
                    model.load_state_dict(state["state_dict"])
                    normalizer = None if state["normalizer"] is None else runner.Normalizer.from_state_dict(state["normalizer"])
                    data = runner.make_loader(frame, 7, False, torch.Generator().manual_seed(99), args.feature_store, task_type)
                    predictions.append(runner.predict(model, data, normalizer, frame.material_id.tolist()))
                np.testing.assert_array_equal(*predictions)

    def test_patch_and_runner_source_mismatch_reject_before_checkpoint_writes(self):
        _, _, frame, candidate, protocol, args = fixture("regression")
        with tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
            trial = Path(temp) / "trial"
            for field in ("adapter_sha256", "segments_source_sha256", "original_scatter_source_sha256"):
                changed = copy.deepcopy(protocol)
                changed["numerical_repair"][field] = "0" * 64
                changed["numerical_repair_sha256"] = runner.digest(changed["numerical_repair"])
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "numerical repair identity"):
                    runner.train_until(trial, candidate, frame, None, 1, 23, 0, "refit", changed, runner.digest(changed), args)
                self.assertFalse(trial.exists())
            changed = {**protocol, "runner_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "runner source identity"):
                runner.train_until(trial, candidate, frame, None, 1, 23, 0, "refit", changed, runner.digest(changed), args)
            self.assertFalse(trial.exists())
            with self.assertRaisesRegex(ValueError, "protocol hash"):
                runner.train_until(trial, candidate, frame, None, 1, 23, 0, "refit", protocol, "incorrect", args)
            self.assertFalse(trial.exists())

    def test_live_source_change_or_callable_replacement_is_rejected(self):
        real_digest = runner.file_digest
        adapter_path = Path(runner._repair_module.__file__).resolve()
        def pretend_changed(path):
            return "0" * 64 if Path(path).resolve() == adapter_path else real_digest(path)
        with patch.object(runner, "file_digest", side_effect=pretend_changed):
            with self.assertRaisesRegex(ValueError, "source changed"):
                runner.numerical_repair_identity()
        with patch.object(runner.aviary_segments, "scatter_reduce", lambda *args, **kwargs: None):
            with self.assertRaisesRegex(RuntimeError, "scope is not active"):
                runner.numerical_repair_identity()

    def test_training_stability_change_and_missing_policy_reject_resume(self):
        _, _, frame, candidate, protocol, args = fixture("regression")
        with tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
            trial = Path(temp) / "trial"
            for field in ("source_sha256", "policy_id", "torch_version"):
                changed = copy.deepcopy(protocol)
                changed["training_stability"][field] = "different"
                changed["training_stability_sha256"] = runner.digest(changed["training_stability"])
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "training stability identity"):
                    runner.train_until(trial, candidate, frame, None, 1, 23, 0, "refit", changed, runner.digest(changed), args)
                self.assertFalse(trial.exists())
            changed = copy.deepcopy(protocol)
            del changed["training_stability"]
            with self.assertRaisesRegex(ValueError, "training stability identity"):
                runner.train_until(trial, candidate, frame, None, 1, 23, 0, "refit", changed, runner.digest(changed), args)
            self.assertFalse(trial.exists())

    def test_nonfinite_stable_loss_stops_before_optimizer_update(self):
        _, _, frame, candidate, protocol, args = fixture("regression")
        model = runner.make_model(candidate, protocol, "cpu")
        loader = runner.make_loader(frame.iloc[:2], 2, False, torch.Generator().manual_seed(4), args.feature_store, "regression")
        normalizer = runner.Normalizer()
        normalizer.fit(torch.tensor(frame.target.to_numpy(), dtype=torch.float32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        with patch.object(runner._stability_module, "robust_l1_loss_with_floor", return_value=torch.tensor(float("nan"))), \
             patch.object(runner._stability_module, "guarded_optimizer_step", side_effect=AssertionError("Must not update")):
            with self.assertRaisesRegex(runner.TrainingNumericsError, "Non-finite training loss"):
                runner.evaluate_training_epoch(model, loader, optimizer, normalizer, None, "regression")

    def test_classifier_search_refit_and_smoke_guard(self):
        inputs, targets, _, candidate, protocol, args = fixture("classification")
        task = FakeTask(inputs, targets)
        protocol_hash = runner.digest(protocol)
        with tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
            root = Path(temp)
            folder = root / "fold_0"
            folder.mkdir()
            full, train, validation = runner.fold_frames(task, 0, protocol, folder)
            self.assertEqual(set(train.target), {0, 1})
            self.assertEqual(set(validation.target), {0, 1})
            selection = runner.search_fold(0, train, validation, folder, protocol, protocol_hash, args)
            manifest = runner.refit_fold(task, 0, full, selection, folder, protocol, protocol_hash, args)
            values = np.asarray(runner.read_json(folder / "predictions.json")["predictions"])
            self.assertTrue(((values > 0) & (values < 1)).all())
            self.assertEqual(len(manifest["members"]), 3)
            for index in range(3):
                state = torch.load(folder / "refit" / f"member_{index}" / "last.pt", weights_only=False)
                self.assertIsNone(state["normalizer"])
                self.assertEqual(manifest["members"][index]["training_samples"], 32)
            runner.refit_fold(task, 0, full, selection, folder, protocol, protocol_hash, args)
            for fold in range(1, 5):
                (root / f"fold_{fold}").mkdir()
                (root / f"fold_{fold}" / "completed.json").write_text("{}")
            runner.finalize(None, task, root, protocol, protocol_hash)
            self.assertFalse((root / "results.json.gz").exists())

    def test_single_item_classification_batch_and_positive_probability(self):
        inputs, _, frame, candidate, protocol, args = fixture("classification")
        model = runner.make_model(candidate, protocol, "cpu")
        generator = torch.Generator().manual_seed(3)
        data = runner.make_loader(frame.iloc[:1], 1, False, generator, args.feature_store, "classification")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        metrics = runner.evaluate_training_epoch(model, data, optimizer, None, None, "classification")
        self.assertTrue(np.isfinite(metrics["Loss"]))
        values = runner.predict(model, data, None, frame.material_id.iloc[:1].tolist())
        self.assertEqual(values.shape, (1,))
        self.assertGreater(values[0], 0)
        self.assertLess(values[0], 1)

    def test_ce_l1_and_robust_all_use_guarded_optimizer_step(self):
        for task_type, robust in (("classification", False), ("regression", False), ("regression", True)):
            with self.subTest(task_type=task_type, robust=robust):
                _, _, frame, candidate, protocol, args = fixture(task_type, robust=robust)
                model = runner.make_model(candidate, protocol, "cpu")
                data = runner.make_loader(frame.iloc[:8], 4, False, torch.Generator().manual_seed(3), args.feature_store, task_type)
                normalizer = None
                if task_type == "regression":
                    normalizer = runner.Normalizer()
                    normalizer.fit(torch.tensor(frame.target.to_numpy(), dtype=torch.float32))
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
                with patch.object(runner._stability_module, "guarded_optimizer_step", wraps=runner._stability_module.guarded_optimizer_step) as guarded, \
                     patch.object(runner._stability_module, "robust_l1_loss_with_floor", wraps=runner._stability_module.robust_l1_loss_with_floor) as floored:
                    metrics = runner.evaluate_training_epoch(model, data, optimizer, normalizer, torch.nn.functional.l1_loss, task_type)
                self.assertEqual(guarded.call_count, 2)
                self.assertEqual(floored.call_count, 2 if robust else 0)
                self.assertTrue(np.isfinite(metrics["Loss"]))
                self.assertTrue(np.isfinite(metrics["LargestGradientNormBeforeClip"]))
                self.assertGreater(metrics["LargestGradientNormBeforeClip"], 0)
                self.assertLessEqual(float(torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(parameter.grad.double()) for parameter in model.parameters() if parameter.grad is not None
                ]))), 1.000001)

    def test_auc_ranking_uses_maximum_and_earliest_tie(self):
        _, _, _, _, protocol, _ = fixture("classification")
        result = {"candidate_id": "tiny", "history": [{"epoch": 1, "validation_score": 0.7}, {"epoch": 2, "validation_score": 0.8}, {"epoch": 3, "validation_score": 0.8}]}
        self.assertEqual(runner.ranking_row(result, 3, protocol)["best_epoch"], 2)
        rows = [{"candidate_id": "tiny", "validation_score": 0.7}, {"candidate_id": "tiny_frozen", "validation_score": 0.9}]
        self.assertEqual(runner.sorted_ranking(rows, protocol)[0]["candidate_id"], "tiny_frozen")


class ScopeLifecycleTests(unittest.TestCase):
    def test_formal_device_and_threads_match_plan_smoke_records_explicit_override(self):
        plan = {"execution": {"device": "cpu", "threads": 4}}
        with patch.object(runner.torch, "get_num_threads", return_value=4):
            runner.check_execution(SimpleNamespace(device="cpu", smoke=False), plan)
        with patch.object(runner.torch, "get_num_threads", return_value=2):
            with self.assertRaisesRegex(ValueError, "Formal execution threads"):
                runner.check_execution(SimpleNamespace(device="cpu", smoke=False), plan)
            runner.check_execution(SimpleNamespace(device="cpu", smoke=True), plan)
        with self.assertRaisesRegex(ValueError, "frozen task plan"):
            runner.check_execution(SimpleNamespace(device="cuda", smoke=False), plan)
        with patch.object(runner.torch, "get_num_threads", return_value=2):
            # Metadata checks only: no CUDA tensor/device access in this test.
            gpu_plan = {"execution": {"device": "cuda", "threads": 2}}
            runner.check_execution(SimpleNamespace(device="cuda", smoke=False), gpu_plan)
            runner.check_execution(SimpleNamespace(device="cpu", smoke=True), gpu_plan)
            with self.assertRaisesRegex(ValueError, "frozen task plan"):
                runner.check_execution(SimpleNamespace(device="cpu", smoke=False), gpu_plan)
        for declared in ({}, {"device": "cpu", "threads": True}, {"device": "auto", "threads": 2}):
            with self.assertRaisesRegex(ValueError, "explicitly declare"):
                runner.check_execution(SimpleNamespace(device="cpu", smoke=True), {"execution": declared})

    def test_execute_keeps_repair_active_and_restores_after_exception(self):
        original = runner.aviary_segments.scatter_reduce
        def body(args):
            self.assertEqual(runner.numerical_repair_identity()["fix_id"], "aviary_grouped_extrema_native_v1")
            raise RuntimeError("test lifecycle")
        with patch.object(runner, "_execute", side_effect=body):
            with self.assertRaisesRegex(RuntimeError, "test lifecycle"):
                runner.execute(SimpleNamespace())
        self.assertIs(runner.aviary_segments.scatter_reduce, original)
        with self.assertRaisesRegex(RuntimeError, "scope is not active"):
            runner.predict(None, None, None, [])

    def test_old_protocol_directory_is_rejected_before_any_write(self):
        with tempfile.TemporaryDirectory(dir=SOURCE / "tests") as temp:
            root = Path(temp)
            runner.write_json(root / "protocol.json", {"protocol_version": 2})
            (root / "status.json").write_text("preserved old status")
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            with self.assertRaisesRegex(ValueError, "version-5 protocol"):
                runner.execute(SimpleNamespace(output=root))
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})


if __name__ == "__main__":
    unittest.main()
