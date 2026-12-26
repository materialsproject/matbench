"""Synthetic filesystem integration tests; never training or scientific results.

The fixtures have 13 named tasks with five invented samples each and fabricated
passing verifier reports. The official Matbench serializer is replaced only in
these tests, so no dataset or test labels are loaded. Production completeness,
hash-binding, copy, packaging, and idempotence logic still execute normally.
"""

from __future__ import annotations

import gzip
import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location("testing_" + name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


merger = module("merge_results")
packager = module("package_results")


def fake_assemble(inputs, manifest, destination, existing=None):
    if existing:
        shutil.copy2(existing, destination)
    else:
        with gzip.open(destination, "wt") as handle:
            json.dump({"tasks": {name: item["result"]["tasks"][name] for name, item in inputs.items()},
                       "user_metadata": {"synthetic_fixture_only": True}}, handle)


class MergePackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="synthetic-merge-package-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.tasks = self.root / "runs"
        self.tasks.mkdir()
        self.gap = self.tasks / merger.GAP
        self.merged, self.output = self.root / "merged", self.root / "output"
        self.baseline, self.gap_archive = self.root / "baseline", self.root / "gap_archive"
        self.baseline.mkdir(); self.gap_archive.mkdir()
        for name in ("run_task.py", "verify_task.py", "merge_results.py", "package_results.py", "scatter_extrema.py", "prior_experiments.json",
                     "training_stability.py", "training_stability_identity.json", "numerical_repair_identity.json"):
            shutil.copy2(HERE / name, self.source / name)
        old_archive = ROOT / "outputs/roost_expt_gap_tuned"
        for name in ("results.json.gz", "summary.json", "verification.json", "info.json", "requirements.txt"):
            shutil.copy2(old_archive / name, self.gap_archive / name)
        old_baseline = ROOT / "outputs/roost_expt_gap"
        for name in ("results.json.gz", "summary.json", "verification.json", "info.json", "requirements.txt"):
            shutil.copy2(old_baseline / name, self.baseline / name)
        config = json.loads((old_baseline / "config.json").read_text())
        software = {"python": config["python"], "distributions": config["packages"],
                    "sources": {key: {"commit": value} for key, value in config["source_commits"].items()}}
        task_specs = {name: (5, *metadata[1:]) for name, metadata in packager.TASKS.items()}
        self.repair = merger.read(HERE / "numerical_repair_identity.json")["numerical_repair"]
        identity = merger.read(HERE / "training_stability_identity.json")
        self.stability = identity.get("training_stability", identity)
        repair_fields = {"numerical_repair": self.repair, "numerical_repair_sha256": merger.digest(self.repair),
                         "training_stability": self.stability, "training_stability_sha256": merger.digest(self.stability)}
        entries = []
        for name, (n_samples, input_type, task_type, unit) in task_specs.items():
            directory = self.tasks / name
            directory.mkdir(exist_ok=True)
            plan = {"task": name, "synthetic_fixture_only": True, **repair_fields}
            plan_path = self.source / "plans" / (name + ".json")
            merger.write(plan_path, plan)
            runner = self.source / "run_task.py"
            official_unit = None if task_type == "classification" else unit
            protocol = {
                "task": name, "smoke": False, "limit_train": 0, "protocol_version": 5, **repair_fields,
                "declared_plan": plan, "declared_plan_sha256": merger.digest(plan),
                "member_seed_offsets": [0, 101, 211], "runner_sha256": merger.sha(runner),
                "execution": {"device": "cpu", "threads": 4}, "software": software,
                "task_metadata": {"n_samples": n_samples, "input_type": input_type, "task_type": task_type, "unit": official_unit},
                "raw_dataset_sha256": "0" * 64, "epoch_budget_upper_bound_all_five_folds": 8250,
            }
            protocol_hash = merger.digest(protocol)
            merger.write(directory / "protocol.json", protocol)
            metrics = {"rocauc": .75, "accuracy": .5, "balanced_accuracy": .5, "f1": .5} if task_type == "classification" else {"mae": .25, "rmse": .4, "mape": .1, "max_error": 1.0}
            scores = {key: {"mean": value, "std": 0.0, "min": value, "max": value} for key, value in metrics.items()}
            fold_results, rows = {}, []
            for fold in range(5):
                folder = directory / f"fold_{fold}"
                selection = {"candidate": {"id": "synthetic"}, "selected_epoch": 1, "validation_score": .5}
                row = {"fold": fold, "smoke": False, "members": [{"seed": 1}, {"seed": 2}, {"seed": 3}],
                       "candidate_id": "synthetic", "selected_epoch": 1, "validation_selection": selection, "test_scores": metrics}
                rows.append(row)
                for filename, value in (("split", {}), ("selection", selection), ("stage_one", {}), ("completed", row), ("predictions", {"synthetic": True})):
                    merger.write(folder / (filename + ".json"), value)
                for phase, count in (("search", 1), ("refit", 3)):
                    for index in range(count):
                        trial = folder / phase / f"trial_{index}"
                        merger.write(trial / "identity.json", {"synthetic": True})
                        merger.write(trial / "history.json", [{"epoch": 1, "seconds": .01}])
                fold_results[f"fold_{fold}"] = {"data": {f"synthetic-{name}-{fold}": .5}, "scores": metrics, "parameters": {}}
            result = {"tasks": {name: {"dataset_name": name, "results": fold_results}}, "user_metadata": {"synthetic_fixture_only": True}}
            with gzip.open(directory / "results.json.gz", "wt") as handle:
                json.dump(result, handle)
            merger.write(directory / "summary.json", {"task": name, "test_samples": n_samples, "protocol_sha256": protocol_hash, "folds": rows, "scores": scores})
            verification = {
                "status": "passed", "task": name, "test_samples": n_samples, "protocol_version": 5, **repair_fields,
                "verifier_sha256": merger.sha(self.source / "verify_task.py"),
                "results_sha256": merger.sha(directory / "results.json.gz"), "protocol_sha256": protocol_hash,
                "runner_sha256": protocol["runner_sha256"], "plan_file_sha256": merger.sha(plan_path),
                "declared_plan_sha256": merger.digest(plan), "scores": scores,
                "folds": [{"fold": fold, "checks_passed": True} for fold in range(5)],
                "artifact_sha256": {str(path.relative_to(directory)): merger.sha(path) for path in directory.rglob("*.json")},
            }
            merger.write(directory / "verification.json", verification)
            merger.write(directory / "status.json", {"state": "completed", "invocation_wall_seconds": 1.0})
            merger.write(directory / "invocations/fixture.json", {"synthetic_fixture_only": True})
            entries.append({"name": name, "n_samples": n_samples, "input_type": input_type,
                            "task_type": task_type, "unit": official_unit, "raw_dataset_sha256": "0" * 64,
                            "plan_path": "plans/" + name + ".json", "plan_sha256": merger.sha(plan_path),
                            "device": "cpu", "threads": 4, "reused_existing_result": False})
        self.manifest = self.source / "plan.json"
        merger.write(self.manifest, {"tasks": entries, "algorithm": packager.ALGORITHM, "authors": packager.AUTHORS,
                                    "protocol_version": 5, "homogeneous_training_profile": True,
                                    "issue": "https://github.com/materialsproject/matbench/issues/116",
                                    "prior_test_exposure": "Synthetic fixture only; not scientific results.", **repair_fields})
        patches = [patch.object(merger, "HERE", self.source),
                   patch.object(merger, "assemble_matbench", fake_assemble),
                   patch.object(packager, "HERE", self.source), patch.object(packager, "TASKS", task_specs),
                   patch.object(packager, "BASELINE_DIR", self.baseline), patch.object(packager, "GAP_ARCHIVE", self.gap_archive)]
        for context in patches:
            context.start(); self.addCleanup(context.stop)

    def merge(self):
        return merger.merge(self.tasks, self.merged, self.manifest)

    def test_merge_package_idempotence_and_latest_checks(self):
        original_gap = (self.gap / "results.json.gz").read_bytes()
        first = self.merge()
        self.assertEqual((self.merged / "tasks" / merger.GAP / "results.json.gz").read_bytes(), original_gap)
        self.assertEqual(first["task_count"], 13)
        second = self.merge()
        self.assertEqual(first["results_sha256"], second["results_sha256"])
        merger.write(self.merged / "runtime.json", {"wall_seconds": 12, "timing_scope": "synthetic concurrent wall"})
        packager.package(self.merged, self.output)
        merger.write(self.output / "checks/official_checks.json", {"status": "old-synthetic"})
        merger.write(self.merged / "checks/official_checks.json", {"status": "new-synthetic"})
        merger.write(self.merged / "runtime.json", {"wall_seconds": 15, "timing_scope": "synthetic concurrent wall"})
        final = packager.package(self.merged, self.output)
        self.assertEqual(packager.read(self.output / "checks/official_checks.json")["status"], "new-synthetic")
        self.assertEqual(packager.read(self.output / "submission/checks/official_checks.json")["status"], "new-synthetic")
        self.assertEqual(packager.read(self.output / "runtime.json")["wall_seconds"], 15)
        self.assertEqual(packager.read(self.output / "submission/runtime.json")["wall_seconds"], 15)
        self.assertEqual((self.output / "results.json.gz").read_bytes(), (self.merged / "results.json.gz").read_bytes())
        self.assertEqual((self.output / "tasks" / merger.GAP / "results.json.gz").read_bytes(), original_gap)
        for name in ("archive", "submission_archive"):
            with zipfile.ZipFile(final[name]) as z:
                self.assertIsNone(z.testzip())
                self.assertFalse(any(path.endswith(".pt") for path in z.namelist()))
                self.assertTrue(any(path.endswith("checks/official_checks.json") for path in z.namelist()))
        self.assertEqual(packager.read(self.output / "info.json")["authors"], "liuxiaotong (liuxiaotong15)")
        self.assertEqual(packager.read(self.output / "info.json")["algorithm"], "RooSt-tuned(3)-stable")
        self.assertIn("not total elapsed time and is not GPU-hours", (self.output / "README.md").read_text())
        self.assertEqual(packager.read(self.output / "compute.json")["new_task_count"], 13)
        self.assertEqual(packager.read(self.output / "provenance.json")["reused_prior_task_count"], 0)
        self.assertTrue((self.output / "submission/scatter_extrema.py").is_file())
        self.assertTrue((self.output / "submission/training_stability.py").is_file())
        identity = packager.read(self.output / "submission/training_stability_identity.json")
        self.assertEqual(identity.get("training_stability", identity), self.stability)
        self.assertTrue(packager.read(self.output / "verification.json")["uniform_training_stability"])
        self.assertIn("all 13 scores from the completed", (self.output / "README.md").read_text())
        self.assertEqual((self.output / "prior_experiments.json").read_bytes(), (self.source / "prior_experiments.json").read_bytes())
        self.assertFalse(list((self.output / "historical_context").rglob("results.json.gz")))

    def test_missing_task_never_creates_merged_or_submission(self):
        shutil.rmtree(self.tasks / "matbench_steels")
        with self.assertRaisesRegex(ValueError, "Missing regular file"):
            self.merge()
        self.assertFalse(self.merged.exists())
        self.assertFalse(self.output.exists())

    def test_tampered_verification_evidence_is_rejected(self):
        merger.write(self.tasks / "matbench_steels/fold_0/selection.json", {"changed": True})
        with self.assertRaisesRegex(ValueError, "verified artifact changed"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_package_rejects_post_merge_mutation(self):
        self.merge()
        merger.write(self.merged / "tasks/matbench_glass/summary.json", {"changed": True})
        with self.assertRaisesRegex(ValueError, "verified artifact changed"):
            packager.package(self.merged, self.output)
        self.assertFalse(self.output.exists())

    def test_legacy_gap_protocol_is_rejected(self):
        protocol = merger.read(self.gap / "protocol.json")
        protocol["protocol_version"] = 2
        merger.write(self.gap / "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "protocol version 5"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_mixed_repair_even_with_rehashed_identity_is_rejected(self):
        protocol = merger.read(self.gap / "protocol.json")
        protocol["numerical_repair"]["torch_version"] = "different-build"
        protocol["numerical_repair_sha256"] = merger.digest(protocol["numerical_repair"])
        merger.write(self.gap / "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "numerical repair identity differs"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_declared_historical_reuse_is_rejected(self):
        plan = merger.read(self.manifest)
        plan["tasks"][0]["reused_existing_result"] = True
        merger.write(self.manifest, plan)
        with self.assertRaisesRegex(ValueError, "historical imports are forbidden"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_adapter_changed_after_verification_is_rejected(self):
        with (self.source / "scatter_extrema.py").open("a") as handle:
            handle.write("\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "adapter source changed"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_package_rejects_adapter_changed_after_merge(self):
        self.merge()
        with (self.source / "scatter_extrema.py").open("a") as handle:
            handle.write("\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "adapter source changed"):
            packager.package(self.merged, self.output)
        self.assertFalse(self.output.exists())

    def test_v2_or_dielectric_only_recovery_protocol_is_rejected(self):
        path = self.tasks / "matbench_dielectric" / "protocol.json"
        protocol = merger.read(path)
        for version in (3, 4):
            with self.subTest(protocol_version=version):
                protocol["protocol_version"] = version
                merger.write(path, protocol)
                with self.assertRaisesRegex(ValueError, "protocol version 5"):
                    self.merge()
                self.assertFalse(self.merged.exists())

    def test_missing_global_stability_is_rejected(self):
        plan = merger.read(self.manifest)
        del plan["training_stability"]
        merger.write(self.manifest, plan)
        with self.assertRaisesRegex(ValueError, "uniform all-task stability policy"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_mixed_profile_suite_manifest_is_rejected(self):
        plan = merger.read(self.manifest)
        plan["homogeneous_training_profile"] = False
        merger.write(self.manifest, plan)
        with self.assertRaisesRegex(ValueError, "homogeneous protocol-5"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_mixed_full_stability_identity_is_rejected(self):
        path = self.tasks / "matbench_dielectric" / "protocol.json"
        protocol = merger.read(path)
        protocol["training_stability"]["scope"] = "matbench_dielectric; all search and refit trials"
        protocol["training_stability_sha256"] = merger.digest(protocol["training_stability"])
        merger.write(path, protocol)
        with self.assertRaisesRegex(ValueError, "training stability identity differs"):
            self.merge()

    def test_changed_stability_verification_is_rejected(self):
        path = self.tasks / "matbench_glass" / "verification.json"
        report = merger.read(path)
        report["training_stability_sha256"] = "0" * 64
        merger.write(path, report)
        with self.assertRaisesRegex(ValueError, "training stability identity differs"):
            self.merge()

    def test_changed_stability_helper_is_rejected(self):
        with (self.source / "training_stability.py").open("a") as handle:
            handle.write("\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "stability helper source changed"):
            self.merge()
        self.assertFalse(self.merged.exists())

    def test_changed_stability_sidecar_is_rejected(self):
        path = self.source / "training_stability_identity.json"
        identity = merger.read(path)
        frozen = identity.get("training_stability", identity)
        frozen["scope"] = "different"
        if "training_stability" in identity:
            identity["training_stability_sha256"] = merger.digest(frozen)
        merger.write(path, identity)
        with self.assertRaisesRegex(ValueError, "frozen helper identity"):
            self.merge()

    def test_execution_thread_mismatch_is_rejected(self):
        plan = merger.read(self.manifest)
        plan["tasks"][0]["threads"] = 2
        merger.write(self.manifest, plan)
        with self.assertRaisesRegex(ValueError, "execution threads"):
            self.merge()

    def test_package_rejects_stability_helper_changed_after_merge(self):
        self.merge()
        with (self.source / "training_stability.py").open("a") as handle:
            handle.write("\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "stability helper source changed"):
            packager.package(self.merged, self.output)
        self.assertFalse(self.output.exists())

    def test_package_rejects_false_uniform_policy_claim(self):
        self.merge()
        path = self.merged / "verification.json"
        report = merger.read(path)
        report["uniform_training_stability"] = False
        merger.write(path, report)
        with self.assertRaisesRegex(ValueError, "Merged training stability identity differs"):
            packager.package(self.merged, self.output)
        self.assertFalse(self.output.exists())


class OfficialSerializerTests(unittest.TestCase):
    def test_real_matbench_merge_preserves_all_archived_task_objects(self):
        """Use public archived predictions, never datasets or target labels."""
        try:
            from matbench.bench import MatbenchBenchmark
        except ImportError:
            self.skipTest("The official serializer check needs the project's Matbench environment")
        archive = ROOT / "work/matbench/benchmarks/matbench_v0.1_dummy/results.json.gz"
        with tempfile.TemporaryDirectory(prefix="synthetic-official-serializer-") as temporary:
            directory = Path(temporary)
            # Source predictions are an existing public archive, not newly
            # generated results. Serialization is tested without calling load(),
            # get_test_data(), record(), or any target-based scorer.
            with contextlib.redirect_stdout(io.StringIO()):
                historical = MatbenchBenchmark.from_file(str(archive))
                inputs = {}
                for name in sorted(merger.EXPECTED_NAMES):
                    single = MatbenchBenchmark(autoload=False, subset=[name])
                    single.tasks_map[name] = historical.tasks_map[name]
                    folder = directory / name
                    folder.mkdir()
                    single.to_file(str(folder / "results.json.gz"))
                    inputs[name] = {"directory": folder, "result": merger.read_result(folder / "results.json.gz")}
                identity = merger.read(HERE / "training_stability_identity.json")
                stability = identity.get("training_stability", identity)
                manifest = {"algorithm": "Synthetic archive serializer test", "authors": "Fixture only",
                            "issue": "https://github.com/materialsproject/matbench/issues/116",
                            "prior_test_exposure": "Existing public Dummy archive; not new experiments.",
                            **merger.read(HERE / "numerical_repair_identity.json"),
                            "training_stability": stability, "training_stability_sha256": merger.digest(stability)}
                first, second = directory / "first.json.gz", directory / "second.json.gz"
                merger.assemble_matbench(inputs, manifest, first)
                merger.assemble_matbench(inputs, manifest, second, existing=first)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            combined = merger.read_result(first)
            self.assertEqual(set(combined["tasks"]), merger.EXPECTED_NAMES)
            for name in merger.EXPECTED_NAMES:
                self.assertEqual(combined["tasks"][name], inputs[name]["result"]["tasks"][name])


if __name__ == "__main__":
    unittest.main()
