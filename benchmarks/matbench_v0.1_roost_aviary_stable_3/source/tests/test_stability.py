"""CPU-only numerical contract tests; no official task training or GPU access."""
import hashlib
import importlib.util
import math
from pathlib import Path
import unittest

import torch
from aviary.losses import robust_l1_loss

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("independent_stability_tests", ROOT / "training_stability.py")
stability = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stability)


class StabilityTests(unittest.TestCase):
    def test_identity_is_explicit_and_binds_source(self):
        identity = stability.training_stability_identity()
        self.assertTrue(identity["changes_objective_and_optimization"])
        self.assertTrue(identity["requires_fresh_five_fold_training"])
        self.assertEqual(identity["source_sha256"], hashlib.sha256((ROOT / "training_stability.py").read_bytes()).hexdigest())
        self.assertEqual(identity["gradient_clipping"]["max_norm"], 1.0)
        self.assertEqual(identity["robust_l1"]["sigma_floor_normalized"], 1e-3)

    def test_actual_failed_batch_floor_makes_loss_and_head_gradients_finite(self):
        path = ROOT.parent / "roost_dielectric_diagnostics/first_nonfinite_inputs.pt"
        if not path.exists():
            self.skipTest("Local captured training-batch diagnostic is not distributed")
        inputs = torch.load(path, map_location="cpu", weights_only=False)["loss_inputs"]
        mean = inputs["mean"].clone().requires_grad_()
        log_std = inputs["log_std"].clone().requires_grad_()
        target = inputs["target"]
        self.assertFalse(torch.isfinite(robust_l1_loss(mean, log_std, target)))
        loss = stability.robust_l1_loss_with_floor(mean, log_std, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(mean.grad).all())
        self.assertTrue(torch.isfinite(log_std.grad).all())
        self.assertTrue((log_std.grad[log_std < math.log(1e-3)] == 0).all())

    def test_floor_formula_gradient_and_unchanged_above_floor(self):
        mean = torch.tensor([0.3, -2.0], dtype=torch.float64, requires_grad=True)
        log_std = torch.tensor([-20.0, 0.2], dtype=torch.float64, requires_grad=True)
        target = torch.zeros(2, dtype=torch.float64)
        effective = torch.tensor([math.log(1e-3), 0.2], dtype=torch.float64)
        expected = (math.sqrt(2) * mean.detach().abs() * effective.neg().exp() + effective).mean()
        actual = stability.robust_l1_loss_with_floor(mean, log_std, target)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        torch.testing.assert_close(mean.grad, math.sqrt(2) * mean.detach().sign() * effective.neg().exp() / 2)
        self.assertEqual(log_std.grad[0].item(), 0.0)
        self.assertAlmostEqual(log_std.grad[1].item(), (1 - math.sqrt(2) * 2 * math.exp(-0.2)) / 2)
        uncapped = torch.tensor([0.0, 1.0], dtype=torch.float64)
        torch.testing.assert_close(stability.robust_l1_loss_with_floor(mean, uncapped, target), robust_l1_loss(mean, uncapped, target))

    def test_float64_loss_only_cannot_represent_real_case_fp32_gradient(self):
        mean = torch.tensor([-106.95937], requires_grad=True)
        log_std = torch.tensor([-309.32080], requires_grad=True)
        loss = robust_l1_loss(mean.double(), log_std.double(), torch.tensor([0.517972], dtype=torch.float64))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertFalse(torch.isfinite(mean.grad).all())
        self.assertFalse(torch.isfinite(log_std.grad).all())

    def test_floor_does_not_bound_upstream_jacobian_or_prevent_overflow_alone(self):
        parameter = torch.tensor([0.0], requires_grad=True)
        mean = parameter * 1e38
        loss = stability.robust_l1_loss_with_floor(mean, torch.tensor([-20.0]), torch.ones(1))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertFalse(torch.isfinite(parameter.grad).all())

    def test_fp64_global_norm_clips_huge_finite_gradients(self):
        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model.weight.grad = torch.full_like(model.weight, 1e30)
        self.assertFalse(torch.isfinite(torch.linalg.vector_norm(model.weight.grad)))
        previous = model.weight.detach().clone()
        report = stability.guarded_optimizer_step(model, optimizer)
        self.assertAlmostEqual(report["gradient_norm_before_clip"] / 1e30, math.sqrt(2), places=6)
        self.assertLessEqual(float(torch.linalg.vector_norm(model.weight.grad.double())), 1.000001)
        torch.testing.assert_close(model.weight, previous - 0.1 * model.weight.grad)

    def test_nonfinite_grad_or_existing_state_is_rejected_before_step(self):
        for field in ("gradient", "state"):
            model = torch.nn.Linear(1, 1, bias=False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            model.weight.grad = torch.ones_like(model.weight)
            if field == "gradient":
                model.weight.grad.fill_(float("inf"))
            else:
                optimizer.state[model.weight]["diagnostic"] = torch.tensor(float("nan"))
            previous = model.weight.detach().clone()
            with self.subTest(field=field), self.assertRaises(stability.StabilityNumericsError):
                stability.guarded_optimizer_step(model, optimizer)
            torch.testing.assert_close(model.weight, previous)

    def test_output_loss_and_post_step_guards_fail_explicitly(self):
        for value in ([torch.tensor(float("inf"))], torch.tensor(float("nan"))):
            with self.assertRaises(stability.StabilityNumericsError):
                stability.assert_finite(value, "output_or_loss")
        model = torch.nn.Linear(1, 1, bias=False)
        class BadOptimizer:
            state = {}
            def step(self):
                self.state["bad"] = torch.tensor(float("inf"))
        model.weight.grad = torch.ones_like(model.weight)
        with self.assertRaisesRegex(stability.StabilityNumericsError, "optimizer_state_after_step"):
            stability.guarded_optimizer_step(model, BadOptimizer())


if __name__ == "__main__":
    unittest.main()
