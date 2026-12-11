"""Uniform objective and optimization stability policy for all 13 Matbench tasks.

This intentionally changes the unrestricted heteroscedastic Laplace objective
and optimizer trajectory. It is not an algebraically equivalent repair.
For robust regression, targets and sigma use the training-split normalized target.
Ordinary L1 and classification CE retain their objectives; all candidates share
the same clipping and finite-value guards during both search and refit.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

SIGMA_FLOOR = 1e-3
MAX_GRAD_NORM = 1.0
CLIP_EPSILON = 1e-6
POLICY_ID = "roost_all_tasks_sigma_floor_global_clip_v1"


class StabilityNumericsError(RuntimeError):
    """A non-finite value was detected; the trial must stop without skipping."""


def training_stability_identity():
    return {
        "policy_id": POLICY_ID,
        "scope": "all 13 Matbench v0.1 tasks; all search and refit trials",
        "robust_l1": {
            "sigma_floor_normalized": SIGMA_FLOOR,
            "effective_log_std": "clamp_min(raw_log_std, log(sigma_floor_normalized))",
            "formula": "mean(sqrt(2)*abs(mean-target)*exp(-effective_log_std)+effective_log_std)",
            "below_floor_log_std_gradient": "zero; torch.clamp_min boundary convention",
            "applies_to": "all robust regression candidates; ordinary L1 and classification CE objectives unchanged",
        },
        "gradient_clipping": {
            "applies_to": "all candidates, including ordinary L1 and classification CE",
            "norm_type": 2.0,
            "max_norm": MAX_GRAD_NORM,
            "norm_dtype": "float64",
            "coefficient": "min(1, max_norm/(global_norm+epsilon))",
            "epsilon": CLIP_EPSILON,
            "timing": "after backward and finite raw-gradient check; before optimizer.step",
        },
        "finite_guards": ["output", "loss", "raw_gradients", "parameters_before_step",
                          "optimizer_state_before_step", "parameters_after_step", "optimizer_state_after_step"],
        "failure_policy": "stop trial; never skip batch or sanitize non-finite values",
        "changes_objective_and_optimization": True,
        "requires_fresh_five_fold_training": True,
        "torch_version": str(torch.__version__),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def robust_l1_loss_with_floor(pred_mean, pred_log_std, target):
    effective_log_std = pred_log_std.clamp_min(math.log(SIGMA_FLOOR))
    return (math.sqrt(2.0) * (pred_mean - target).abs()
            * torch.exp(-effective_log_std) + effective_log_std).mean()


def _tensors(value, prefix):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for index, (key, item) in enumerate(value.items()):
            name = key if isinstance(key, (str, int)) else f"entry_{index}"
            yield from _tensors(item, f"{prefix}.{name}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _tensors(item, f"{prefix}[{index}]")


def assert_finite(value, label):
    """Batch device checks; resolve a precise offending name only on failure."""
    groups = {}
    for name, tensor in _tensors(value, label):
        groups.setdefault(tensor.device, []).append((name, tensor))
    for rows in groups.values():
        checks = [torch.isfinite(tensor).all() for _, tensor in rows]
        if not bool(torch.stack(checks).all()):
            bad = [name for (name, _), finite in zip(rows, checks, strict=True) if not bool(finite)]
            raise StabilityNumericsError(f"Non-finite {label}: {', '.join(bad)}")


@torch.no_grad()
def guarded_optimizer_step(model, optimizer):
    """Validate, clip finite gradients using a FP64 global norm, step, validate.

    A post-step failure terminates the trial; the caller must not checkpoint the
    failed epoch. No rollback or automatic retry is performed.
    """
    parameters = dict(model.named_parameters())
    gradients = {name: parameter.grad for name, parameter in parameters.items() if parameter.grad is not None}
    if not gradients:
        raise StabilityNumericsError("No gradients are available for optimizer step")
    if any(gradient.is_sparse for gradient in gradients.values()):
        raise StabilityNumericsError("Sparse gradients are unsupported by the frozen clipping policy")
    assert_finite(parameters, "parameters_before_step")
    assert_finite(optimizer.state, "optimizer_state_before_step")
    assert_finite(gradients, "raw_gradients")
    device = next(iter(gradients.values())).device
    norms = [torch.linalg.vector_norm(gradient.to(dtype=torch.float64)).to(device)
             for gradient in gradients.values()]
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    assert_finite(total_norm, "global_gradient_norm")
    coefficient = (MAX_GRAD_NORM / (total_norm + CLIP_EPSILON)).clamp(max=1.0)
    for gradient in gradients.values():
        gradient.mul_(coefficient.to(device=gradient.device, dtype=gradient.dtype))
    optimizer.step()
    assert_finite(parameters, "parameters_after_step")
    assert_finite(optimizer.state, "optimizer_state_after_step")
    return {"gradient_norm_before_clip": float(total_norm),
            "gradient_clip_coefficient": float(coefficient)}
