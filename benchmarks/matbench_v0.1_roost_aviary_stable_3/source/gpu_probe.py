"""Host-only CUDA preflight for repaired attention and the uniform v3 policy.

CPU tests exercise the same small synthetic loss/optimizer checks. main() always
requires CUDA and never falls back to CPU. No official dataset is accessed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
import aviary.segments as segments

HERE = Path(__file__).resolve().parent
POLICY_ID = "roost_all_tasks_sigma_floor_global_clip_v1"


def load_sibling(filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, HERE / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Missing local probe dependency: {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_sibling("run_task.py", "roost_v3_gpu_probe_runner")
stability = load_sibling("training_stability.py", "roost_v3_gpu_probe_stability")


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def repaired_attention_check(device):
    gate = nn.Linear(1, 1, bias=False).to(device)
    pool = segments.WeightedAttentionPooling(gate, nn.Identity()).to(device)
    with torch.no_grad():
        gate.weight.fill_(1.0)
        pool.pow.fill_(1.0)
    source = torch.tensor([[100.0], [0.0]], device=device, requires_grad=True)
    index = torch.tensor([0, 0], device=device)
    weights = torch.tensor([[0.5], [0.5]], device=device)
    with runner.numerical_repair_scope():
        result = pool(source, index, weights)
        reference = (torch.softmax(source, dim=0) * source).sum(dim=0, keepdim=True)
        torch.testing.assert_close(result, reference)
        result.sum().backward()
        gradients = [source.grad, gate.weight.grad, pool.pow.grad]
        require(torch.isfinite(result).all(), "Repaired attention output was non-finite")
        require(all(g is not None and bool(torch.isfinite(g).all()) for g in gradients),
                "Repaired attention backward was non-finite")
        return runner.numerical_repair_identity()


def training_case(device, case):
    """One real backward/AdamW step through the shared policy helper."""
    if case not in ("robust_l1", "ordinary_l1", "cross_entropy", "large_finite_gradient"):
        raise ValueError(f"Unknown probe case: {case}")
    n_outputs = 2 if case in ("robust_l1", "cross_entropy") else 1
    model = nn.Linear(2, n_outputs, bias=True, device=device, dtype=torch.float32)
    with torch.no_grad():
        model.weight.fill_(0.25)
        model.bias.zero_()
        if case == "robust_l1":
            model.weight[1].zero_()
            model.bias[1].fill_(-100.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    scale = 1e30 if case == "large_finite_gradient" else 64.0
    inputs = torch.tensor([[scale, scale], [scale, scale]], device=device)
    output = model(inputs)
    stability.assert_finite(output, "preflight output")
    if case == "robust_l1":
        mean, log_std = output.unbind(dim=1)
        require(torch.all(log_std < -90), "Robust probe did not exercise the uncertainty floor")
        loss = stability.robust_l1_loss_with_floor(mean, log_std, torch.zeros_like(mean))
    elif case == "ordinary_l1":
        loss = torch.nn.functional.l1_loss(output[:, 0], torch.zeros_like(output[:, 0]))
    elif case == "cross_entropy":
        loss = torch.nn.functional.cross_entropy(output, torch.zeros(2, device=device, dtype=torch.long))
    else:
        loss = output.mean()
    require(loss.dtype == torch.float32, "Preflight unexpectedly changed training precision")
    stability.assert_finite(loss, "preflight loss")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    require(all(g is not None and bool(torch.isfinite(g).all()) for g in gradients),
            "Preflight raw gradients were absent or non-finite")
    flat = torch.cat([g.detach().flatten() for g in gradients])
    independent_norm = torch.linalg.vector_norm(flat.to(torch.float64))
    require(independent_norm.dtype == torch.float64 and independent_norm.device.type == torch.device(device).type,
            "FP64 global norm ran on another device or precision")
    float32_norm_finite = bool(torch.isfinite(torch.linalg.vector_norm(flat)))
    if case == "large_finite_gradient":
        require(not float32_norm_finite and bool(torch.isfinite(independent_norm)),
                "Stress case failed to distinguish FP32 overflow from the FP64 norm")
    before = [parameter.detach().clone() for parameter in model.parameters()]
    metrics = stability.guarded_optimizer_step(model, optimizer)
    require(abs(metrics["gradient_norm_before_clip"] / float(independent_norm) - 1.0) < 1e-12,
            "Shared helper norm disagrees with independent FP64 norm")
    clipped_norm = torch.linalg.vector_norm(torch.cat([parameter.grad.detach().flatten().double() for parameter in model.parameters()]))
    require(bool(torch.isfinite(clipped_norm)) and float(clipped_norm) <= 1.0 + 1e-6,
            "Global gradients were not clipped to the fixed norm limit")
    require(0 < metrics["gradient_clip_coefficient"] < 1, "Preflight did not exercise actual gradient clipping")
    stability.assert_finite(dict(model.named_parameters()), "preflight updated parameters")
    stability.assert_finite(optimizer.state, "preflight Adam state")
    require(any(not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)),
            "Optimizer did not update any parameter")
    require(len(optimizer.state) == len(before), "Adam did not initialize all parameter states")
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq"):
            require(key in state and state[key].device.type == torch.device(device).type,
                    f"Adam {key} is absent or on the wrong device")
        require(float(state["step"]) == 1.0, "Preflight must perform exactly one optimizer step")
    return {
        "status": "passed", "case": case, "device": torch.device(device).type,
        "precision": "float32", "loss": float(loss.detach()),
        "raw_outputs_loss_gradients_finite": True,
        "fp64_norm_device": independent_norm.device.type,
        "float32_norm_finite": float32_norm_finite,
        "gradient_norm_before_clip": metrics["gradient_norm_before_clip"],
        "gradient_clip_coefficient": metrics["gradient_clip_coefficient"],
        "gradient_norm_after_clip": float(clipped_norm),
        "parameters_and_adam_state_finite": True, "optimizer_steps": 1,
    }


def training_stability_check(device):
    identity = stability.training_stability_identity()
    require(identity["policy_id"] == POLICY_ID, "CUDA probe loaded a legacy or task-specific stability policy")
    require(identity == runner.training_stability_identity(), "Runner and probe stability identities differ")
    cases = [training_case(device, case) for case in
             ("robust_l1", "ordinary_l1", "cross_entropy", "large_finite_gradient")]
    return {"status": "passed", "training_stability": identity,
            "training_stability_sha256": digest(identity), "cases": cases}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("Usage: gpu_probe.py OUTPUT_JSON")
    report = {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "protocol_version": 5}
    try:
        require(report["cuda_available"], "CUDA is required; CPU fallback is forbidden")
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        report["nvidia_smi"] = smi.stdout.strip()
        report["nvidia_smi_error"] = smi.stderr.strip()
        torch.cuda.init()
        report["device"] = torch.cuda.get_device_name(0)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        x = torch.randn((512, 512), device="cuda")
        y = x @ x.T
        require(torch.isfinite(y).all(), "CUDA matrix multiplication returned non-finite output")
        report["finite_result"] = True
        report["numerical_repair"] = repaired_attention_check("cuda")
        report["repaired_attention_forward_backward"] = "passed"
        report["training_stability_check"] = training_stability_check("cuda")
        torch.cuda.synchronize()
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)
    Path(argv[0]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
