"""Scheduler control-flow checks with mocked workers; never starts CUDA."""
import copy
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("all_tasks_suite_tests", HERE / "run_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=HERE / "tests")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.here = self.root / "source"
        self.run = self.root / "runs"
        self.out = self.root / "outputs"
        self.here.mkdir()
        dataset_dir = self.root / "work/datasets"
        dataset_dir.mkdir(parents=True)
        upstream = self.root / "work/aviary/aviary"
        upstream.mkdir(parents=True)
        for path in (self.here / "scatter_extrema.py", upstream / "segments.py", upstream / "scatter.py"):
            path.write_text("# fixed synthetic source\n")
        self.repair = {
            "fix_id": "aviary_grouped_extrema_native_v1",
            "adapter_sha256": suite.sha(self.here / "scatter_extrema.py"),
            "segments_source_sha256": suite.sha(upstream / "segments.py"),
            "original_scatter_source_sha256": suite.sha(upstream / "scatter.py"),
        }
        self.repair_hash = suite.digest(self.repair)
        (self.here / "training_stability.py").write_text("# uniform stability source\n")
        self.stability = {"policy_id": "roost_all_tasks_sigma_floor_global_clip_v1",
                          "scope": "all 13 Matbench v0.1 tasks; all search and refit trials",
                          "source_sha256": suite.sha(self.here / "training_stability.py")}
        self.stability_hash = suite.digest(self.stability)
        suite.write(self.here / "training_stability_identity.json", self.stability)
        tasks = []
        for name in sorted(suite.EXPECTED_TASK_NAMES):
            relative = f"plans/{name}.json"
            suite.write(self.here / relative, {"task": name, "budget": {"total_epochs_upper_bound": 10},
                        "numerical_repair": self.repair, "numerical_repair_sha256": self.repair_hash,
                        "training_stability": self.stability, "training_stability_sha256": self.stability_hash,
                        "execution": {"device": "cpu" if name in suite.EXPECTED_CPU_TASKS else "cuda",
                                      "threads": 4 if name in suite.EXPECTED_CPU_TASKS else 2}})
            (dataset_dir / f"{name}.json.gz").write_bytes(name.encode())
            task = {
                "name": name, "device": "cpu" if name in suite.EXPECTED_CPU_TASKS else "cuda",
                "threads": 4 if name in suite.EXPECTED_CPU_TASKS else 2, "n_samples": 5,
                "reused_existing_result": False, "plan_path": relative,
                "plan_sha256": suite.sha(self.here / relative),
                "raw_dataset_sha256": suite.sha(dataset_dir / f"{name}.json.gz"),
            }
            tasks.append(task)
        self.manifest = {
            "protocol_version": 5, "homogeneous_training_profile": True,
            "numerical_repair": self.repair, "numerical_repair_sha256": self.repair_hash,
            "training_stability": self.stability, "training_stability_sha256": self.stability_hash,
            "tasks": tasks,
            "task_order": [task["name"] for task in tasks if not task["reused_existing_result"]],
            "worker_configuration": {"gpu_workers": 3, "cpu_workers": 1, "gpu_threads": 2, "cpu_threads": 4, "cpu_tasks": sorted(suite.EXPECTED_CPU_TASKS)},
        }
        suite.write(self.here / "plan.json", self.manifest)
        (self.here / "run_task.py").write_text("# frozen test source\n")
        (self.here / "verify_task.py").write_text("# frozen verifier source\n")
        suite.write(self.here / "code_manifest.json", {"files": {"run_task.py": suite.sha(self.here / "run_task.py")}})
        for name, value in {"HERE": self.here, "ROOT": self.root, "RUN": self.run, "OUT": self.out}.items():
            patcher = patch.object(suite, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        suite.STOP.clear()
        self.addCleanup(suite.STOP.clear)

    def prepare_completed(self, task, write_verification=True):
        folder = self.run / task["name"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.json.gz").write_bytes(b"finished-v3-result")
        (folder / "evidence.json").write_text("{}")
        plan = suite.read(self.here / task["plan_path"])
        protocol = {"protocol_version": 5, "task": task['name'], "smoke": False, "limit_train": 0,
                    "execution": plan['execution'],
                    "training_stability": self.stability, "training_stability_sha256": self.stability_hash,
                    "numerical_repair": self.repair,
                    "numerical_repair_sha256": self.repair_hash,
                    "runner_sha256": suite.sha(self.here / "run_task.py"),
                    "declared_plan_sha256": suite.digest(plan)}
        suite.write(folder / "protocol.json", protocol)
        report = {"status": "passed", "results_sha256": suite.sha(folder / "results.json.gz"),
                  "protocol_version": 5, "plan_file_sha256": task['plan_sha256'],
                  "task": task['name'], "test_samples": 5,
                  "folds": [{"fold": fold, "checks_passed": True,
                             "members": [{"member": member} for member in range(3)]} for fold in range(5)],
                  "artifact_sha256": {"evidence.json": suite.sha(folder / "evidence.json")},
                  "training_stability": self.stability, "training_stability_sha256": self.stability_hash,
                  "protocol_sha256": suite.digest(protocol), "runner_sha256": protocol["runner_sha256"],
                  "verifier_sha256": suite.sha(self.here / "verify_task.py"),
                  "declared_plan_sha256": suite.digest(plan), "numerical_repair": self.repair,
                  "numerical_repair_sha256": self.repair_hash}
        if write_verification:
            suite.write(folder / "verification.json", report)
        return report

    def test_all_thirteen_are_fresh_and_repair_is_mandatory(self):
        changed = copy.deepcopy(self.manifest)
        changed['homogeneous_training_profile'] = False
        with self.assertRaisesRegex(ValueError, 'uniform training profile'):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        next(task for task in changed["tasks"] if task["name"] == "matbench_expt_gap")["reused_existing_result"] = True
        with self.assertRaisesRegex(ValueError, "fresh corrected runs"):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        del changed["numerical_repair"]
        with self.assertRaisesRegex(ValueError, "identity is missing"):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        changed["numerical_repair_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        changed["numerical_repair"]["fix_id"] = "wrong-repair"
        changed["numerical_repair_sha256"] = suite.digest(changed["numerical_repair"])
        with self.assertRaisesRegex(ValueError, "adapter changed"):
            suite.check_inputs(changed)

    def test_identity_resume_and_source_plan_change_rejection(self):
        identity = suite.check_inputs(self.manifest)
        suite.freeze_launch(identity)
        suite.freeze_launch(identity)
        with self.assertRaisesRegex(ValueError, "Resume refused"):
            suite.freeze_launch({**identity, "python": "another-interpreter"})
        source = self.here / "run_task.py"
        source.write_text("# changed source\n")
        with self.assertRaisesRegex(ValueError, "Released source changed"):
            suite.check_inputs(self.manifest)
        source.write_text("# frozen test source\n")
        plan = self.here / self.manifest["tasks"][0]["plan_path"]
        plan.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Task plan changed"):
            suite.check_inputs(self.manifest)

    def test_fixed_lane_and_complete_task_order_enforced(self):
        changed = copy.deepcopy(self.manifest)
        next(task for task in changed["tasks"] if task["name"] == "matbench_steels")["device"] = "cuda"
        with self.assertRaisesRegex(ValueError, "lane assignment"):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        changed["task_order"].pop()
        with self.assertRaisesRegex(ValueError, "every new task exactly once"):
            suite.check_inputs(changed)
        changed = copy.deepcopy(self.manifest)
        changed["worker_configuration"]["gpu_workers"] = 4
        with self.assertRaisesRegex(ValueError, "three CUDA workers"):
            suite.check_inputs(changed)

    def test_parallel_lanes_never_exceed_declared_limits(self):
        guard, ready = threading.Lock(), threading.Event()
        active, peak, seen = {"cpu": 0, "cuda": 0}, {"cpu": 0, "cuda": 0}, []
        def worker(task, phase, config):
            device = task["device"]
            with guard:
                active[device] += 1
                peak[device] = max(peak[device], active[device])
                seen.append((task["name"], device))
                if active == {"cpu": 1, "cuda": 3}:
                    ready.set()
            ready.wait(timeout=2)
            time.sleep(0.01)
            with guard:
                active[device] -= 1
            return {"task": task["name"], "phase": phase, "status": "passed", "device": device}
        with patch.object(suite, "run_one", side_effect=worker):
            failures = suite.parallel_phase(self.manifest, "smoke", {})
        self.assertEqual(failures, [])
        self.assertEqual(peak, {"cpu": 1, "cuda": 3})
        self.assertEqual(len(seen), 13)
        self.assertEqual({name for name, device in seen if device == "cpu"}, suite.EXPECTED_CPU_TASKS)
        self.assertEqual(dict(seen)["matbench_expt_gap"], "cuda")

    def test_formal_failure_never_reaches_merge_or_package(self):
        calls = []
        def command(argv, *args, **kwargs):
            calls.append(list(map(str, argv)))
            return 0
        with patch.object(sys, "argv", ["run_suite.py"]), \
             patch.object(suite, "command", side_effect=command), \
             patch.object(suite, "parallel_phase", side_effect=[[], ["matbench_glass"]]), \
             patch.object(suite, "timing_estimate"), \
             patch.object(suite.signal, "signal"):
            code = suite.main()
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)  # GPU probe and self-tests only; both mocked.
        self.assertFalse(any("merge_results.py" in token or "package_results.py" in token for call in calls for token in call))
        self.assertFalse((self.run / "merged/results.json.gz").exists())
        self.assertFalse(self.out.exists())
        self.assertEqual(suite.read(self.run / "status.json")["state"], "failed")

    def test_runner_failure_skips_verification_and_reuses_verified_result(self):
        task = next(task for task in self.manifest["tasks"] if not task["reused_existing_result"])
        with patch.object(suite, "command", return_value=7) as command:
            result = suite.run_one(task, "formal", self.manifest["worker_configuration"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(command.call_count, 1)
        self.prepare_completed(task)
        with patch.object(suite, "command", side_effect=AssertionError("Completed task was relaunched")):
            result = suite.run_one(task, "formal", self.manifest["worker_configuration"])
        self.assertTrue(result["reused_completed_run"])

    def test_stale_or_missing_verifier_identity_is_not_reused(self):
        task = self.manifest["tasks"][0]
        good = self.prepare_completed(task)
        folder = self.run / task["name"]
        for field in ("protocol_sha256", "runner_sha256", "verifier_sha256", "numerical_repair", "numerical_repair_sha256",
                      "training_stability", "training_stability_sha256", "plan_file_sha256", "folds", "artifact_sha256"):
            changed = copy.deepcopy(good)
            del changed[field]
            suite.write(folder / "verification.json", changed)
            with self.subTest(field=field):
                self.assertFalse(suite.completed_and_verified(folder, task))

    def test_stability_must_be_identical_for_all_tasks_and_present_on_resume(self):
        changed = copy.deepcopy(self.manifest)
        del changed['training_stability']
        with self.assertRaisesRegex(ValueError, 'identity is missing'):
            suite.check_inputs(changed)
        task = self.manifest['tasks'][0]
        path = self.here / task['plan_path']
        plan = suite.read(path)
        plan['training_stability'] = {**self.stability, 'scope': 'one task only'}
        suite.write(path, plan)
        task['plan_sha256'] = suite.sha(path)
        with self.assertRaisesRegex(ValueError, 'stability differs'):
            suite.check_inputs(self.manifest)

    def test_completed_evidence_tampering_is_not_reused(self):
        task = self.manifest['tasks'][0]
        self.prepare_completed(task)
        folder = self.run / task['name']
        self.assertTrue(suite.completed_and_verified(folder, task))
        (folder / 'evidence.json').write_text('{"changed": true}')
        self.assertFalse(suite.completed_and_verified(folder, task))

    def test_incomplete_or_wrong_task_report_cannot_skip_training(self):
        task = self.manifest['tasks'][0]
        good = self.prepare_completed(task)
        folder = self.run / task['name']
        for bad in ('task', 'fold_check', 'member_count', 'limited'):
            report = copy.deepcopy(good)
            protocol = suite.read(folder / 'protocol.json')
            if bad == 'task':
                report['task'] = protocol['task'] = 'unrelated_task'
            elif bad == 'fold_check':
                report['folds'][0]['checks_passed'] = False
            elif bad == 'member_count':
                report['folds'][0]['members'].pop()
            else:
                protocol['limit_train'] = 32
            suite.write(folder / 'protocol.json', protocol)
            report['protocol_sha256'] = suite.digest(protocol)
            suite.write(folder / 'verification.json', report)
            with self.subTest(case=bad):
                self.assertFalse(suite.completed_and_verified(folder, task))
            self.prepare_completed(task)

    def test_timing_reads_actual_seconds_history_field(self):
        for task in self.manifest["tasks"]:
            if not task["reused_existing_result"]:
                path = self.run / "smoke" / task["name"] / "fold_0/search/candidate/history.json"
                suite.write(path, [{"epoch": 1, "seconds": 2.0}])
        suite.timing_estimate(self.manifest)
        report = suite.read(self.run / "timing_estimate.json")
        self.assertEqual(len(report["tasks"]), 13)
        for task in report["tasks"]:
            self.assertEqual(task["sampled_epochs"], 1)
            self.assertAlmostEqual(task["estimated_serial_task_hours"], 20 / 3600)

    def test_verifier_receives_task_plan_and_lane_threads(self):
        task = next(task for task in self.manifest["tasks"] if task["name"] == "matbench_steels")
        report = self.prepare_completed(task, write_verification=False)
        commands = []
        def command(argv, *args, **kwargs):
            commands.append(list(map(str, argv)))
            if kwargs.get("stdout_path") is not None:
                suite.write(kwargs["stdout_path"], report)
            return 0
        with patch.object(suite, "command", side_effect=command):
            result = suite.run_one(task, "formal", self.manifest["worker_configuration"])
        self.assertEqual(result["status"], "passed")
        verify = commands[1]
        self.assertEqual(verify[verify.index("--plan") + 1], str(self.here / task["plan_path"]))
        self.assertEqual(verify[verify.index("--threads") + 1], "4")

    def test_success_flag_without_repair_provenance_fails_verification(self):
        task = self.manifest["tasks"][0]
        self.prepare_completed(task, write_verification=False)
        def command(argv, *args, **kwargs):
            if kwargs.get("stdout_path") is not None:
                suite.write(kwargs["stdout_path"], {"status": "passed"})
            return 0
        with patch.object(suite, "command", side_effect=command):
            result = suite.run_one(task, "formal", self.manifest["worker_configuration"])
        self.assertEqual(result["status"], "failed")
        self.assertFalse((self.run / task["name"] / "verification.json").exists())

    def test_stop_before_spawn_never_launches_a_subprocess(self):
        suite.STOP.set()
        with patch.object(suite.subprocess, "Popen", side_effect=AssertionError("No child may launch")):
            self.assertEqual(suite.command(["unused"], self.run / "unused.log"), 130)


if __name__ == "__main__":
    unittest.main()
