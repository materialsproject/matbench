"""CPU/helper and mocked host checks; never initialize CUDA or run nvidia-smi."""
import contextlib
import importlib.util
import io
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v3_gpu_probe_cpu_test", HERE / "gpu_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class CpuProbeTests(unittest.TestCase):
    def test_repaired_attention_cpu_only(self):
        with patch.object(probe.torch.cuda, "init", side_effect=AssertionError("CUDA is forbidden")), \
             patch.object(probe.subprocess, "run", side_effect=AssertionError("No nvidia-smi")):
            identity = probe.repaired_attention_check("cpu")
        self.assertEqual(identity["fix_id"], "aviary_grouped_extrema_native_v1")

    def test_all_losses_adam_and_large_gradient_norm_on_cpu(self):
        with patch.object(probe.torch.cuda, "init", side_effect=AssertionError("CUDA is forbidden")), \
             patch.object(probe.subprocess, "run", side_effect=AssertionError("No nvidia-smi")):
            report = probe.training_stability_check("cpu")
        self.assertEqual(report["training_stability"]["policy_id"], "roost_all_tasks_sigma_floor_global_clip_v1")
        self.assertEqual([row["case"] for row in report["cases"]],
                         ["robust_l1", "ordinary_l1", "cross_entropy", "large_finite_gradient"])
        for row in report["cases"]:
            self.assertEqual(row["status"], "passed")
            self.assertEqual(row["optimizer_steps"], 1)
            self.assertEqual(row["fp64_norm_device"], "cpu")
            self.assertTrue(row["parameters_and_adam_state_finite"])
            self.assertLessEqual(row["gradient_norm_after_clip"], 1.000001)
        self.assertFalse(report["cases"][-1]["float32_norm_finite"])

    def test_missing_clipping_or_legacy_policy_is_rejected(self):
        def bypass(model, optimizer):
            optimizer.step()
            return {"gradient_norm_before_clip": 1.0, "gradient_clip_coefficient": 1.0}
        with patch.object(probe.stability, "guarded_optimizer_step", side_effect=bypass):
            with self.assertRaisesRegex(RuntimeError, "norm disagrees|not clipped|actual gradient"):
                probe.training_case("cpu", "ordinary_l1")
        with patch.object(probe.stability, "training_stability_identity", return_value={"policy_id": "legacy"}):
            with self.assertRaisesRegex(RuntimeError, "legacy or task-specific"):
                probe.training_stability_check("cpu")

    def test_main_without_cuda_fails_before_driver_or_cpu_fallback(self):
        with tempfile.TemporaryDirectory(dir=HERE / "tests") as temp, \
             patch.object(probe.torch.cuda, "is_available", return_value=False), \
             patch.object(probe.torch.cuda, "init", side_effect=AssertionError("No CUDA init")), \
             patch.object(probe.subprocess, "run", side_effect=AssertionError("No nvidia-smi")), \
             patch.object(probe, "training_stability_check", side_effect=AssertionError("No CPU fallback")), \
             contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp) / "probe.json"
            self.assertEqual(probe.main([str(path)]), 1)
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("CUDA is required", report["error"])

    def test_mocked_cuda_requires_every_training_check(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory(dir=HERE / "tests") as temp, \
                 patch.object(probe.torch.cuda, "is_available", return_value=True), \
                 patch.object(probe.torch.cuda, "init"), \
                 patch.object(probe.torch.cuda, "get_device_name", return_value="mock CUDA"), \
                 patch.object(probe.torch.cuda, "synchronize"), \
                 patch.object(probe.subprocess, "run", return_value=SimpleNamespace(stdout="mock", stderr="")), \
                 patch.object(probe.torch, "randn", return_value=torch.ones((2, 2))), \
                 patch.object(probe, "repaired_attention_check", return_value={"fix_id": "mock"}) as attention, \
                 patch.object(probe, "training_stability_check", side_effect=RuntimeError("guard failed") if fail else None,
                              return_value={"status": "passed", "cases": ["mock-only"]}) as training, \
                 contextlib.redirect_stdout(io.StringIO()):
                path = Path(temp) / "probe.json"
                self.assertEqual(probe.main([str(path)]), int(fail))
                report = json.loads(path.read_text())
                self.assertEqual(report["status"], "failed" if fail else "passed")
                attention.assert_called_once_with("cuda")
                training.assert_called_once_with("cuda")
                if fail:
                    self.assertIn("guard failed", report["error"])


if __name__ == "__main__":
    unittest.main()
