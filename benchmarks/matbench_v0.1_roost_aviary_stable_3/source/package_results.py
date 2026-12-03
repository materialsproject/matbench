#!/usr/bin/env python3
"""Create a local all-task RooSt draft only after all 13 tasks are verified.

Input is merge_results.py's completed merged directory. No model is trained,
no test labels are read, and no remote service is modified by this helper.
Original per-task v3 gzip files are copied intact. Historical scores are never
imported into the current result.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
ALGORITHM = "RooSt-tuned(3)-stable"
FIX_ID = "aviary_grouped_extrema_native_v1"
STABILITY_ID = "roost_all_tasks_sigma_floor_global_clip_v1"
STABILITY_SCOPE = "all 13 Matbench v0.1 tasks; all search and refit trials"
AUTHORS = "liuxiaotong (liuxiaotong15)"
GAP = "matbench_expt_gap"
GAP_RESULTS_SHA256 = "eb1e696faac91916d19e0b4bcb9b4d0759d2c65d1b7e12dab010adc73bfa253a"
BASELINE_RESULTS_SHA256 = "22ac6cd70ef2c3e54fdc1ed290d6b6a934f2ff81e1674a395669a620e243039e"
BASELINE_MAE = 0.4418407550093991
BASELINE_DIR = WORKSPACE / "outputs" / "roost_expt_gap"
GAP_ARCHIVE = WORKSPACE / "outputs" / "roost_expt_gap_tuned"
TASKS = {
    "matbench_steels": (312, "composition", "regression", "MPa"),
    "matbench_jdft2d": (636, "structure", "regression", "meV/atom"),
    "matbench_phonons": (1265, "structure", "regression", "cm^-1"),
    GAP: (4604, "composition", "regression", "eV"),
    "matbench_dielectric": (4764, "structure", "regression", "unitless"),
    "matbench_expt_is_metal": (4921, "composition", "classification", "unitless"),
    "matbench_glass": (5680, "composition", "classification", "unitless"),
    "matbench_log_gvrh": (10987, "structure", "regression", "log10(GPa)"),
    "matbench_log_kvrh": (10987, "structure", "regression", "log10(GPa)"),
    "matbench_perovskites": (18928, "structure", "regression", "eV/unit cell"),
    "matbench_mp_gap": (106113, "structure", "regression", "eV"),
    "matbench_mp_is_metal": (106113, "structure", "classification", "unitless"),
    "matbench_mp_e_form": (132752, "structure", "regression", "eV/atom"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON value {value} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def regular(path):
    require(path.is_file() and not path.is_symlink(), f"Missing regular file: {path}")
    return path


def safe_relative(base, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe artifact path: {relative}")
    result = base / rel
    require(not any(p.is_symlink() for p in (result, *result.parents) if p != base.parent), f"Artifact symlink is not supported: {result}")
    return result


def check_hashes(base, mapping, label):
    require(isinstance(mapping, dict) and bool(mapping), f"{label}: missing artifact_sha256 map")
    for relative, expected in mapping.items():
        require(sha(regular(safe_relative(base, relative))) == expected, f"{label}: verified artifact changed: {relative}")


def read_result(path):
    with gzip.open(regular(path), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def close(actual, expected, label):
    require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10),
            f"{label}: {actual!r} differs from {expected!r}")


def checked_inputs(run_dir):
    """Fail closed before creating deliverables; do not independently score labels."""
    result = read_result(run_dir / "results.json.gz")
    report = read(regular(run_dir / "verification.json"))
    regular(run_dir / "merge_manifest.json")
    regular(run_dir / "summary.json")
    plan = read(regular(run_dir / "plan.json"))
    require(plan.get("algorithm") == ALGORITHM,
            "Merged suite algorithm differs from this all-task package")
    require(plan.get("protocol_version") == 5 and plan.get("homogeneous_training_profile") is True,
            "The package requires a homogeneous protocol-5 suite manifest")
    repair = plan.get("numerical_repair")
    require(isinstance(repair, dict) and repair.get("fix_id") == FIX_ID,
            "Missing v3 numerical repair identity")
    require(plan.get("numerical_repair_sha256") == digest(repair)
            and report.get("numerical_repair") == repair
            and report.get("numerical_repair_sha256") == digest(repair), "Merged repair identity differs")
    require(repair.get("adapter_sha256") == sha(regular(HERE / "scatter_extrema.py")),
            "The numerical repair adapter source changed")
    stability = plan.get("training_stability")
    require(isinstance(stability, dict) and stability.get("policy_id") == STABILITY_ID
            and stability.get("scope") == STABILITY_SCOPE, "The v3 package requires the uniform all-task training stability policy")
    require(plan.get("training_stability_sha256") == digest(stability)
            and report.get("training_stability") == stability
            and report.get("training_stability_sha256") == digest(stability)
            and report.get("uniform_training_stability") is True, "Merged training stability identity differs")
    require(stability.get("source_sha256") == sha(regular(HERE / "training_stability.py")),
            "The training stability helper source changed")
    identity = read(regular(HERE / "training_stability_identity.json"))
    frozen = identity.get("training_stability", identity)
    require(frozen == stability and identity.get("training_stability_sha256", digest(frozen)) == digest(stability),
            "Frozen training stability identity changed")
    entries = plan.get("tasks", [])
    require(len(entries) == 13 and {entry.get("name") for entry in entries} == set(TASKS)
            and all(entry.get("reused_existing_result") is False for entry in entries),
            "The v3 package requires 13 new tasks; historical imports are forbidden")
    require(report.get("status") == "passed", "Merged independent verification did not pass")
    require(report.get("task_count") == 13 and report.get("fold_count") == 65,
            "A submission requires all 13 tasks and 65 official folds")
    require(set(result.get("tasks", {})) == set(TASKS), "Merged result omits or adds benchmark tasks")
    require(set(report.get("tasks", {})) == set(TASKS), "Merged verification must list every task")
    require(report.get("results_sha256") == sha(run_dir / "results.json.gz"), "Merged results changed after verification")
    check_hashes(run_dir, report.get("artifact_sha256"), "Merged verification")
    task_rows = []
    sources = {}
    for name, (samples, input_type, task_type, unit) in TASKS.items():
        directory = run_dir / "tasks" / name
        single = read_result(directory / "results.json.gz")
        verification = read(regular(directory / "verification.json"))
        protocol = read(regular(directory / "protocol.json"))
        summary = read(regular(directory / "summary.json"))
        entry = report["tasks"][name]
        require(entry.get("new_v3_training") is True and entry.get("reused_existing_result") is False,
                f"{name}: historical scores cannot enter the current result")
        require(protocol.get("protocol_version") == 5, f"{name}: protocol version 5 required")
        for label, evidence in (("protocol", protocol), ("verification", verification), ("merge entry", entry)):
            require(evidence.get("protocol_version") == 5, f"{name}: {label} protocol version 5 required")
            require(evidence.get("numerical_repair") == repair
                    and evidence.get("numerical_repair_sha256") == digest(repair),
                    f"{name}: {label} numerical repair identity differs")
            require(evidence.get("training_stability") == stability
                    and evidence.get("training_stability_sha256") == digest(stability),
                    f"{name}: {label} training stability identity differs")
        require(entry.get("checks_passed") is True, f"{name}: merged checks did not pass")
        require(verification.get("status") == "passed", f"{name}: independent verification did not pass")
        require(verification.get("results_sha256") == sha(directory / "results.json.gz"), f"{name}: task result changed")
        require(verification.get("protocol_sha256") == digest(protocol), f"{name}: task protocol changed")
        if "results_sha256" in entry:
            require(entry["results_sha256"] == verification["results_sha256"], f"{name}: merge/task result fingerprints differ")
        if "verification_sha256" in entry:
            require(entry["verification_sha256"] == sha(directory / "verification.json"), f"{name}: verification report changed")
        check_hashes(directory, verification.get("artifact_sha256"), name)
        require(protocol.get("task") == name and protocol.get("smoke") is False and protocol.get("limit_train") == 0,
                f"{name}: not a formal full-data task run")
        require(len(protocol.get("member_seed_offsets", [])) == 3, f"{name}: expected three refit seeds")
        require(set(single.get("tasks", {})) == {name}, f"{name}: expected a single-task source result")
        require(single["tasks"][name] == result["tasks"][name], f"{name}: merge altered original task data")
        require([row.get("fold") for row in summary.get("folds", [])] == list(range(5)), f"{name}: incomplete summary folds")
        require(summary.get("test_samples") == samples, f"{name}: incorrect sample count")
        require(len(verification.get("folds", [])) == 5 and
                {row.get("fold") for row in verification["folds"]} == set(range(5)) and
                all(row.get("checks_passed") is True for row in verification["folds"]),
                f"{name}: independent fold checks are incomplete")
        folds = single["tasks"][name]["results"]
        require(set(folds) == {f"fold_{f}" for f in range(5)}, f"{name}: official folds are incomplete")
        all_ids = []
        metric = "rocauc" if task_type == "classification" else "mae"
        values = []
        for fold in range(5):
            saved = folds[f"fold_{fold}"]
            predictions = saved["data"]
            require(all(isinstance(value, float) and math.isfinite(value) for value in predictions.values()),
                    f"{name}/{fold}: finite floating-point predictions required")
            if task_type == "classification":
                require(all(0 <= value <= 1 for value in predictions.values()), f"{name}/{fold}: invalid probabilities")
            all_ids.extend(predictions)
            values.append(saved["scores"][metric])
            row = summary["folds"][fold]
            require(len(row.get("members", [])) == 3 and row.get("smoke") is False, f"{name}/{fold}: incomplete ensemble")
            require(row["test_scores"] == saved["scores"], f"{name}/{fold}: summary scores changed")
        require(len(all_ids) == len(set(all_ids)) == samples, f"{name}: missing or repeated test IDs")
        mean, std = statistics.mean(values), statistics.pstdev(values)
        close(summary["scores"][metric]["mean"], mean, name + " metric mean")
        close(summary["scores"][metric]["std"], std, name + " metric population std")
        runner = regular(HERE / "run_task.py")
        metadata = protocol.get("task_metadata", {})
        require(metadata.get("task_type") == task_type and metadata.get("input_type") == input_type
                and metadata.get("n_samples") == samples, f"{name}: task metadata differs")
        require(sha(runner) == protocol.get("runner_sha256") == verification.get("runner_sha256"),
                f"{name}: reproducible runner source no longer matches the experiment")
        require(sha(regular(HERE / "verify_task.py")) == verification.get("verifier_sha256"),
                f"{name}: independent verifier source changed")
        declared = next(item for item in entries if item["name"] == name)
        require(type(declared.get("threads")) is int and declared["threads"] > 0
                and protocol["execution"].get("threads") == declared["threads"]
                and protocol["execution"].get("device") == declared["device"], f"{name}: execution differs from frozen device/thread settings")
        sources[name] = directory
        task_rows.append({"task": name, "samples": samples, "official_input_type": input_type,
                          "model_input": "composition", "task_type": task_type, "metric": metric,
                          "unit": unit, "mean": mean, "fold_population_std": std,
                          "scores": summary["scores"], "new_v3_training": True,
                          "protocol_sha256": digest(protocol), "results_sha256": verification["results_sha256"]})
    require(sha(regular(BASELINE_DIR / "results.json.gz")) == BASELINE_RESULTS_SHA256,
            "Preserved baseline result changed")
    return report, task_rows, sources


def task_timing(name, directory):
    protocol = read(directory / "protocol.json")
    rows = []
    for phase in ("search", "refit"):
        for history in sorted(directory.glob(f"fold_*/{phase}/*/history.json")):
            data = read(history)
            seconds = sum(row["seconds"] for row in data)
            require(math.isfinite(seconds) and seconds >= 0, f"Invalid epoch timer: {history}")
            rows.append({"fold": int(history.parts[-4].removeprefix("fold_")), "phase": phase,
                         "trial": history.parent.name, "epochs": len(data), "epoch_seconds": seconds})
    status = read(directory / "status.json") if (directory / "status.json").exists() else {}
    invocations = sorted((directory / "invocations").glob("*.json"))
    wall = status.get("invocation_wall_seconds") if len(invocations) == 1 and status.get("state") == "completed" else None
    return {
        "task": name, "new_v3_training": True, "execution": protocol["execution"],
        "epoch_budget_upper_bound": protocol["epoch_budget_upper_bound_all_five_folds"],
        "completed_epochs": sum(row["epochs"] for row in rows),
        "recorded_completed_epoch_seconds": sum(row["epoch_seconds"] for row in rows),
        "task_wall_seconds_if_single_invocation": wall,
        "invocation_count": len(invocations), "trials": rows,
    }


def compute_metadata(run_dir, sources):
    tasks = {name: task_timing(name, directory) for name, directory in sources.items()}
    current = list(tasks.values())
    runtime = read(run_dir / "runtime.json") if (run_dir / "runtime.json").exists() else None
    return {
        "tasks": tasks, "orchestrator_runtime": runtime,
        "new_task_count": 13, "reused_prior_task_count": 0,
        "new_tasks_completed_epochs": sum(row["completed_epochs"] for row in current),
        "new_tasks_recorded_epoch_seconds_sum": sum(row["recorded_completed_epoch_seconds"] for row in current),
        "new_tasks_wall_seconds_sum_if_every_task_single_invocation": (
            sum(row["task_wall_seconds_if_single_invocation"] for row in current)
            if all(row["task_wall_seconds_if_single_invocation"] is not None for row in current) else None),
        "timing_scope": "All 13 v3 tasks are included. Task wall times overlap with concurrent workers and must not be called total elapsed time or GPU-hours. Epoch timers omit last-checkpoint serialization, preprocessing/setup, final inference/verification, and incomplete work lost at interruption. All earlier experiments are historical and excluded from these totals. Only the orchestrator's explicit runtime report describes concurrent elapsed wall time, with its own stated scope. runtime.json is mutable operational metadata, not independently verified scientific evidence.",
    }


def requirements(sources):
    baseline = read(BASELINE_DIR / "info.json")
    pins = {re.split(r"\s*@\s*|==", value, maxsplit=1)[0]: value
            for value in baseline["requirements"]["python"]}
    software = [read(directory / "protocol.json")["software"] for directory in sources.values()]
    reference = software[0]
    for runtime in software[1:]:
        require(runtime["distributions"] == reference["distributions"], "Mixed dependency versions require explicit separate environment pins")
        for module in ("aviary", "matbench"):
            require(runtime["sources"][module]["commit"] == reference["sources"][module]["commit"],
                    f"Mixed source revisions require separate environment pins: {module}")
    for name, version in reference["distributions"].items():
        if name not in ("aviary-models", "matbench"):
            require(version != "not installed as distribution", f"Unpinned dependency: {name}")
            pins[name] = name + "==" + (version.split("+")[0] if name == "torch" else version)
    for module, distribution, repository in (("aviary", "aviary-models", "CompRhys/aviary"),
                                              ("matbench", "matbench", "materialsproject/matbench")):
        revision = reference["sources"][module]["commit"]
        require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision), f"Missing source pin: {module}")
        pins[distribution] = f"{distribution} @ git+https://github.com/{repository}.git@{revision}"
    return list(pins.values()), reference


def copy(source, destination):
    regular(source)
    require(source.suffix not in (".pt", ".pth", ".tar", ".pkl", ".pickle"), f"Checkpoint/binary is not part of the lightweight package: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source, destination):
    for path in sorted(source.rglob("*")):
        require(not path.is_symlink(), f"Symlink not supported in package: {path}")
        if path.is_file():
            require(path.suffix not in (".pt", ".pth", ".tar", ".pkl", ".pickle"), f"Unexpected checkpoint in merged evidence: {path}")
            copy(path, destination / path.relative_to(source))


def source_bundle(destination):
    required = ("run_task.py", "verify_task.py", "merge_results.py", "package_results.py", "scatter_extrema.py",
                "training_stability.py", "training_stability_identity.json", "plan.json", "prior_experiments.json")
    for name in required:
        regular(HERE / name)
    for path in sorted(HERE.rglob("*")):
        rel = path.relative_to(HERE)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if path.is_file() and path.suffix in (".py", ".json", ".txt", ".md", ".sh"):
            # Restrict recursion to declared task plans and test source; generated
            # run fixtures and scratch files are never submitted as source.
            if len(rel.parts) > 1 and rel.parts[0] not in ("plans", "tests"):
                continue
            if rel.parts[0] == "tests" and path.suffix != ".py":
                continue
            copy(path, destination / rel)


def historical_context(destination):
    """Copy disclosed old summaries only; never import a historical prediction."""
    records = {}
    for label, folder, expected in (("baseline_gap", BASELINE_DIR, BASELINE_RESULTS_SHA256),
                                    ("tuned_gap", GAP_ARCHIVE, GAP_RESULTS_SHA256)):
        require(sha(regular(folder / "results.json.gz")) == expected,
                f"Historical {label} result changed from the disclosed snapshot")
        records[label] = {"scope": "historical_only_excluded_from_current_scores",
                          "results_sha256": expected, "prediction_file_included": False}
        for name in ("summary.json", "verification.json", "info.json", "requirements.txt"):
            copy(regular(folder / name), destination / label / name)
    write(destination / "README.json", {"scope": "Historical records only; no earlier prediction, checkpoint, selection or score is reused for current v3 tasks.",
                                       "records": records})


def documentation(rows, compute, software, checks_exist):
    table = []
    for row in rows:
        timing = compute["tasks"][row["task"]]
        wall = timing["task_wall_seconds_if_single_invocation"]
        wall_text = f"{wall / 3600:.3f}" if wall is not None else "unavailable"
        table.append(f"| `{row['task']}` | {row['samples']:,} | {row['metric'].upper()} | {row['mean']:.8f} ± {row['fold_population_std']:.8f} | {row['unit']} | {timing['execution']['device']} | {wall_text} |")
    runtime_text = ("An orchestrator runtime report is included in `runtime.json`; its stated scope determines concurrent elapsed wall time."
                    if compute["orchestrator_runtime"] is not None else
                    "A complete orchestrator wall-time report was not supplied; concurrent elapsed time is unavailable and is not inferred from task-time sums.")
    checks_text = ("The latest available official checker reports/logs are included in `checks/`; inspect their actual statuses."
                   if checks_exist else "Official post-merge checker logs have not yet been added to this package. Packaging alone does not claim those checks passed.")
    return f"""# {ALGORITHM} on all 13 Matbench tasks

Relates to [materialsproject/matbench#116](https://github.com/materialsproject/matbench/issues/116).
Submitting author: **{AUTHORS}**. This is a **local, unpublished draft**; these files
do not create a GitHub comment or pull request and do not imply leaderboard acceptance.

All 13 tasks and 65 official test folds have independently passed verification.
Every score comes from a new version-3, protocol-5 run with the same scatter
repair and training stability policy. No failed or unfinished task is silently omitted. The
combined result preserves each v3 task's recorded predictions exactly. Earlier
results, model weights and validation selections never enter these current scores.

## Results and timing

| Task | Samples | Metric | Five-fold mean ± population std | Unit | Device | Task wall time (h)* |
|---|---:|---|---:|---|---|---:|
{chr(10).join(table)}

MAE is lower-is-better; probability ROC AUC is higher-is-better. The standard
deviation uses `ddof=0` across five fold scores; it is not a confidence interval.
Scores are the unweighted fold mean, not a pooled prediction metric. Additional
metrics, including balanced accuracy at `p > 0.5`, are retained in each task's
summary and the unchanged result file.

*Task wall time is available here only for a single complete task invocation.
All 13 rows describe the current corrected rerun. Task jobs overlap under
CPU/GPU concurrency, so summing their times
is **not total elapsed time and is not GPU-hours**. {runtime_text}
The 13 new tasks completed {compute['new_tasks_completed_epochs']:,} model epochs;
their recorded epoch timers sum to {compute['new_tasks_recorded_epoch_seconds_sum'] / 3600:.3f}
hours. That sum omits preprocessing/setup, last-checkpoint serialization, final
inference, verification and incomplete work lost on interruption. Full timing
scope, per-task devices and invocation counts are in `compute.json`.

## Model inputs and frozen training procedure

RooSt receives elemental-composition graphs for every task. For the nine official
structure-input tasks, the code uses only each structure's elemental composition;
it discards lattice, coordinates and structural neighborhoods. This is a
composition-only model evaluated on those tasks, not a crystal-structure model.
Polymorphs sharing a composition therefore cannot be distinguished by this input.

The declared per-task plans freeze the candidate set and compute budget before
new test scoring. Each official outer-training fold supplies a seeded 10% inner
validation set. Search candidates run 100 epochs, the two best continue the same
optimizer/random states to 250 total epochs, and inner validation selects the
configuration and earliest best epoch. Regression selects minimum MAE; binary
classification uses a stratified holdout and maximum probability ROC AUC.
See each actual task plan/protocol for its candidate list and exact settings.

The selected model is initialized afresh three times with fixed seeds and
trained for the selected epoch count on the entire outer-training fold, including
the former inner holdout. Regression target normalizers are refitted only on that
training data. The final predictions are unweighted means of three models.
Classification uses two-logit cross-entropy and `softmax[:, 1] = P(target=True)`;
probabilities remain finite floats in [0, 1] and are not thresholded before recording.
All five final fold ensembles finish before their task's test scores are recorded.

## Uniform numerical policy and historical test exposure

All tasks use the process-local `scatter_extrema.py` adapter, identified by the
complete `numerical_repair` dictionary and SHA256 in every plan, protocol and
independent report. It replaces Aviary grouped `amax`/`max` and `amin`/`min` with
PyTorch native extrema reduction (`include_self=False`). Its input clone retains
autograd connectivity and preserves values needed by backward when the upstream
attention code subsequently modifies its gate in place. Other reductions retain
their original implementation. The adapter is scoped and restored on exit; it
does not edit the installed Aviary package.

Protocol version 5 adds one `training_stability.py` policy across **all 13 tasks,
all search trials and all refit members**. Robust L1 uses a standard-deviation
floor of 0.001 in normalized target units, applying the same effective log-standard
deviation to both terms of its loss. This floor changes the robust objective.
Ordinary L1 and cross-entropy objectives are unchanged. Global gradient clipping
at norm 1.0 applies to every candidate, including ordinary L1 and classification
cross-entropy; the norm is computed in float64. Finite-value guards stop a failing
trial rather than skipping batches or sanitizing non-finite values. This changes
optimization and is explicitly recorded in every plan, protocol and verification
report, with the same complete policy identity and helper source hash.

The earlier v1 run exposed an upstream grouped-extrema correctness bug. A later
v2 dielectric refit still failed; CPU replay identified overflow in the robust
loss's `exp(-log_std)`. A separate dielectric recovery used a floor and gradient
clipping, producing a mixed set of 12 v2 tasks and one recovery task. That earlier
set is historical context only. The present run applies the stability policy
uniformly and retrains all 13 tasks from scratch, including new validation search
and all refit seeds; no successful older task is grandfathered in.

The original smaller, one-model gap baseline had MAE **{BASELINE_MAE:.10f} eV**.
Its test performance was observed before the tuned gap experiment was designed.
The earlier tuned gap, v1, and **all 13 scores from the completed 12-v2-plus-one-
dielectric-recovery set were known before this run**. `prior_experiments.json`
freezes the historical score/failure
snapshot, including timestamps and source hashes. A recorded historical
"running" state means running at that snapshot, not an assertion about current
process state. `historical_context/` contains earlier gap summaries separately.
These are historical context only, never candidate rows for the current benchmark.

This is an exploratory follow-up with prior test exposure. The policy was
generalized because of numerical failures and the need for a uniform configuration,
not by selecting the better historical test scores. Candidate grids, seeds,
budgets and ensemble rules remain frozen; each new task selects its configuration
and epoch using only its own training-fold validation data. All corrected results
are reported even when worse than an earlier result. There is **no best-of-old-and-new
selection**, no silent fallback to historical predictions, and no retrospective
candidate addition based on these test scores. This is not an exact reproduction
of the paper's original 10-model ensemble.

## Reproduction and evidence

Observed Python: `{software['python']}`; PyTorch: `{software['distributions']['torch']}`.
`requirements.txt` pins dependencies and Aviary/Matbench Git revisions; task
protocols preserve complete observed software/source hashes and execution settings.
The model uses the pretrained `matscholar200` elemental embedding, with trainability
selected according to the frozen candidate. No external supervised property model
is introduced by this workflow.

The source bundle contains the orchestrator, general task runner, scatter
adapter, stability helper and identity, task plans, independent verifier, merger and packager.
The orchestrator and recorded invocations preserve this host's workspace layout;
they are not a relocatable launcher. From the compact `submission/` directory,
a direct new-task invocation is:

```bash
python -m pip install -r requirements.txt
export MATMINER_DATA="$PWD/datasets"
mkdir -p "$MATMINER_DATA"
python run_task.py --task matbench_steels --plan plans/matbench_steels.json --output runs/tasks/matbench_steels --device cpu --threads 4
python verify_task.py --run-dir runs/tasks/matbench_steels --plan plans/matbench_steels.json --device cpu --threads 4 > runs/tasks/matbench_steels/verification.json
```

Use `--device cuda --threads 2` on the declared GPU tasks. Experimental gap uses this same new
runner and its own `plans/matbench_expt_gap.json`, like every other current task.
The task loader prepares the official dataset in `MATMINER_DATA` if missing;
the runner checks its bytes against the frozen task-plan hash before training.
Exact CPU/GPU or cross-hardware bitwise agreement is not asserted. Do not change
the plan mid-run or reuse a run directory with a changed source/protocol.

Dataset SHA256 and official-split fingerprints are preserved in task protocols
and the available dataset-cache manifest. Raw datasets and model/optimizer
checkpoints are not duplicated in these zip files. Full local checkpoints remain
at the original run paths recorded by the merge manifest. To replay checkpoint
verification, use those runs or retrain from the included sources. This archive
contains full saved predictions and selection histories, not pretrained weights.

## Checks and publication

`verification.json` describes the verified all-task merge; every task also has
its own independent report. Packaging rechecks those fingerprints, full task/fold
coverage, preserved predictions, shared scatter and training-stability identities, and source
identity. {checks_text}
`sha256_manifest.json` fingerprints the delivered files. The compact `submission/`
directory includes the results, source, plans, dependencies, provenance and check
reports, while the complete lightweight archive additionally retains per-epoch
evidence and per-member predictions.

Before a public contribution, run the pinned Matbench submission policy and
repository structure checks on the actual draft folder. Final review and a later
PR are separate from this local packaging step; the intended PR references
**Relates to #116**.

Reference: Goodall and Lee (2020), [Predicting materials properties without crystal
structure](https://doi.org/10.1038/s41467-020-19964-7).
"""


def archive(directory, destination):
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path in sorted(directory.rglob("*")):
                require(not path.is_symlink(), f"Refusing archive symlink: {path}")
                if path.is_file():
                    require(path.suffix not in (".pt", ".pth", ".tar", ".pkl", ".pickle"), "Unexpected checkpoint in archive input")
                    z.write(path, Path(directory.name) / path.relative_to(directory))
        with zipfile.ZipFile(temporary) as z:
            require(z.testzip() is None, "Archive CRC verification failed")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def package(run_dir, output):
    require(run_dir != output and run_dir not in output.parents and output not in run_dir.parents,
            "Merged input and output must be distinct, non-nested directories")
    report, rows, sources = checked_inputs(run_dir)
    require(sha(run_dir / "plan.json") == sha(regular(HERE / "plan.json")), "Suite source plan changed after the merge")
    require(sha(regular(run_dir / "prior_experiments.json")) == sha(regular(HERE / "prior_experiments.json")),
            "Frozen historical disclosure changed after merge")
    result_hash = report["results_sha256"]
    if output.exists() and any(output.iterdir()):
        marker = output / "packaging_manifest.json"
        require(marker.is_file() and read(marker).get("results_sha256") == result_hash,
                "Refusing to overwrite an unrelated output or different result")
    pins, software = requirements(sources)
    compute = compute_metadata(run_dir, sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-package-", dir=output.parent) as temporary:
        stage = Path(temporary)
        copy_tree(run_dir, stage)
        source_bundle(stage / "source")
        # Direct source files and task plans also live at submission root so the
        # official source-file check and local commands work without path edits.
        for path in sorted((stage / "source").iterdir()):
            if path.is_file() and path.suffix in (".py", ".sh"):
                copy(path, stage / path.name)
        if (stage / "source" / "plans").is_dir():
            copy_tree(stage / "source" / "plans", stage / "plans")
        historical_context(stage / "historical_context")
        # Fresh merged checks take precedence over a previous package's logs.
        for folder in (output / "checks", run_dir / "checks"):
            if folder.is_dir():
                copy_tree(folder, stage / "checks")
        write(stage / "compute.json", compute)
        with (stage / "task_scores.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = ("task", "samples", "official_input_type", "model_input", "task_type", "metric", "unit", "mean", "fold_population_std", "new_v3_training")
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)
        selections = []
        for name, directory in sources.items():
            summary = read(directory / "summary.json")
            for row in summary["folds"]:
                selection = row["validation_selection"]
                selections.append({"task": name, "fold": row["fold"], "selected_candidate": row["candidate_id"],
                                   "selected_epoch": row["selected_epoch"], "inner_validation_score": selection.get("validation_score", selection.get("validation_mae_eV")),
                                   "metric": "rocauc" if TASKS[name][2] == "classification" else "mae",
                                   "refit_seeds": [member.get("seed") for member in row["members"]]})
        write(stage / "selections.json", selections)
        provenance = {
            "issue": "https://github.com/materialsproject/matbench/issues/116", "issue_relation": "Relates to #116",
            "authors": AUTHORS, "public_status": "local_unpublished_draft",
            "prior_test_exposure": read(run_dir / "plan.json")["prior_test_exposure"],
            "prior_experiments_sha256": sha(run_dir / "prior_experiments.json"),
            "baseline_results_sha256": BASELINE_RESULTS_SHA256, "baseline_mean_fold_mae_eV": BASELINE_MAE,
            "historical_tuned_gap_results_sha256": GAP_RESULTS_SHA256,
            "historical_scores_policy": "Historical context only. Every current score comes from a new v3 task; no best-of-old-and-new selection or fallback is permitted.",
            "new_v3_task_count": 13, "reused_prior_task_count": 0,
            "numerical_repair": report["numerical_repair"], "numerical_repair_sha256": report["numerical_repair_sha256"],
            "training_stability": report["training_stability"], "training_stability_sha256": report["training_stability_sha256"],
            "uniform_training_stability": True,
            "input_policy": "Elemental composition only, including structure-input tasks; no coordinates or lattice features.",
            "classification_policy": "Three-member mean P(True), probability ROC AUC, no saved hard-label substitution.",
            "models_included": False, "original_run_paths": read(run_dir / "merge_manifest.json"),
        }
        write(stage / "provenance.json", provenance)
        info = {
            "authors": AUTHORS, "algorithm": ALGORITHM,
            "algorithm_long": "Composition-only Aviary RooSt on all 13 Matbench v0.1 tasks and 65 official folds, trained afresh under one native grouped-extrema repair and one training stability policy. Robust L1 applies a normalized sigma floor of 0.001 consistently in both terms; all candidates, including ordinary L1 and classification CE, use global gradient norm clipping at 1.0 with FP64 norm accumulation and finite-value guards. Structure inputs are reduced to elemental-composition graphs. Frozen validation-only candidate/epoch selection is followed by three-seed refits on each complete outer-training fold. Predictions or positive-class probabilities are averaged. No previous task weights, predictions or selections are imported. All 13 scores from the earlier mixed-profile run were already known; this exploratory rerun generalizes the numerical stability policy and reports every result regardless of improvement.",
            "bibtex_refs": read(BASELINE_DIR / "info.json")["bibtex_refs"],
            "notes": "Relates to #116. Local unpublished draft by liuxiaotong (liuxiaotong15). Every protocol-5 task is required and independently verified under the same scatter and training stability policies; older v2 or dielectric-only recovery results cannot substitute. Finite guards and clipping alter optimization; the robust sigma floor changes its objective. Prior all-13 test exposure is disclosed. Source/data hashes, plans, seeds, selection evidence and actual timings are retained. Concurrent task durations are not total elapsed time or GPU-hours. See README.md, prior_experiments.json, provenance.json, compute.json and verification reports. Packaging does not imply maintainer acceptance.",
            "requirements": {"python": pins},
        }
        write(stage / "info.json", info)
        (stage / "requirements.txt").write_text(
            f"# Observed Python {software['python']}, PyTorch {software['distributions']['torch']}.\n"
            "# Exact runtime and source fingerprints remain in each task protocol.\n"
            "# Supplemental pins are retained from the shared baseline environment.\n" + "\n".join(pins) + "\n", encoding="utf-8")
        doc = documentation(rows, compute, software, (stage / "checks").is_dir())
        (stage / "README.md").write_text(doc, encoding="utf-8")
        submission = stage / "submission"
        compact = ("results.json.gz", "info.json", "README.md", "plan.json", "requirements.txt", "summary.json",
                   "verification.json", "merge_manifest.json", "compute.json", "task_scores.csv", "selections.json", "provenance.json", "prior_experiments.json",
                   "training_stability_identity.json", "numerical_repair_identity.json")
        for name in compact:
            copy(stage / name, submission / name)
        if (stage / "runtime.json").is_file():
            copy(stage / "runtime.json", submission / "runtime.json")
        for path in (stage / "source").iterdir():
            if path.is_file() and path.suffix in (".py", ".sh"):
                copy(path, submission / path.name)
        for directory in ("source", "plans", "checks", "historical_context"):
            if (stage / directory).is_dir():
                copy_tree(stage / directory, submission / directory)
        for name in TASKS:
            for filename in ("protocol.json", "summary.json", "verification.json"):
                copy(stage / "tasks" / name / filename, submission / "task_provenance" / name / filename)
        with (submission / "README.md").open("a", encoding="utf-8") as handle:
            handle.write("\nThis compact draft omits full per-epoch/member evidence and original per-task gzip copies. Those are in the accompanying full lightweight archive. Checkpoint replay needs the original full local runs or a retraining; this directory alone does not contain weights.\n")
        write(stage / "packaging_manifest.json", {
            "status": "packaged_after_all_13_tasks_verified", "task_count": 13, "fold_count": 65,
            "results_sha256": result_hash, "verification_sha256": sha(run_dir / "verification.json"),
            "packager_sha256": sha(__file__), "packaged_utc": datetime.now(timezone.utc).isoformat(),
            "input_directory": str(run_dir), "authors": AUTHORS, "public_status": "local_unpublished_draft",
            "numerical_repair": report["numerical_repair"], "numerical_repair_sha256": report["numerical_repair_sha256"],
            "training_stability": report["training_stability"], "training_stability_sha256": report["training_stability_sha256"],
            "uniform_training_stability": True,
            "new_v3_task_count": 13, "reused_prior_task_count": 0,
            "models_included": False,
        })
        output.mkdir(exist_ok=True)
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                target = output / path.relative_to(stage)
                require(not target.is_symlink(), f"Refusing to overwrite a symlink: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, target)
    for directory in (output / "submission", output):
        write(directory / "sha256_manifest.json", {str(path.relative_to(directory)): sha(path)
              for path in sorted(directory.rglob("*")) if path.is_file() and path != directory / "sha256_manifest.json"})
    full_zip = output.with_name(output.name + ".zip")
    compact_zip = output.with_name(output.name + "_submission.zip")
    archive(output, full_zip); archive(output / "submission", compact_zip)
    return {"status": "packaged", "output": str(output), "submission": str(output / "submission"),
            "archive": str(full_zip), "submission_archive": str(compact_zip),
            "results_sha256": result_hash, "task_count": 13, "fold_count": 65}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed merge_results.py output directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.run_dir.resolve(), args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
