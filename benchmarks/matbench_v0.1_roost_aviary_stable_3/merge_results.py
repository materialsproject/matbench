#!/usr/bin/env python3
"""Merge all 13 independently verified RooSt tasks without changing predictions.

Every task must be a fresh protocol-5 run using the same scatter repair and
training stability policy. Historical results are never score candidates. A
missing/failed task or changed evidence aborts before a submission is written.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
GAP = "matbench_expt_gap"
FIX_ID = "aviary_grouped_extrema_native_v1"
STABILITY_ID = "roost_all_tasks_sigma_floor_global_clip_v1"
STABILITY_SCOPE = "all 13 Matbench v0.1 tasks; all search and refit trials"
EXPECTED_NAMES = {
    "matbench_steels", "matbench_jdft2d", "matbench_phonons", GAP,
    "matbench_dielectric", "matbench_expt_is_metal", "matbench_glass",
    "matbench_log_gvrh", "matbench_log_kvrh", "matbench_perovskites",
    "matbench_mp_gap", "matbench_mp_is_metal", "matbench_mp_e_form",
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


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def regular(path):
    require(path.is_file() and not path.is_symlink(), f"Missing regular file: {path}")
    return path


def artifact_path(base, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe artifact path: {relative}")
    path = base / rel
    for component in (path, *path.parents):
        if component == base.parent:
            break
        require(not component.is_symlink(), f"Artifact symlink is not supported: {path}")
    return regular(path)


def read_result(path):
    with gzip.open(regular(path), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def validated_repair(manifest):
    repair = manifest.get("numerical_repair")
    require(isinstance(repair, dict) and repair.get("fix_id") == FIX_ID,
            "The v3 suite requires its declared grouped-extrema numerical repair")
    require(manifest.get("numerical_repair_sha256") == digest(repair), "Suite repair identity digest differs")
    require(repair.get("adapter_sha256") == sha(regular(HERE / "scatter_extrema.py")),
            "The numerical repair adapter source changed")
    return repair


def validated_stability(manifest):
    stability = manifest.get("training_stability")
    require(isinstance(stability, dict) and stability.get("policy_id") == STABILITY_ID
            and stability.get("scope") == STABILITY_SCOPE, "The v3 suite requires the uniform all-task stability policy")
    require(manifest.get("training_stability_sha256") == digest(stability), "Suite stability identity digest differs")
    require(stability.get("source_sha256") == sha(regular(HERE / "training_stability.py")),
            "The training stability helper source changed")
    identity = read(regular(HERE / "training_stability_identity.json"))
    frozen = identity.get("training_stability", identity)
    require(frozen == stability and identity.get("training_stability_sha256", digest(frozen)) == digest(stability),
            "Declared stability identity differs from frozen helper identity")
    return stability


def audit_input(entry, directory, manifest_path):
    name = entry["name"]
    result = read_result(directory / "results.json.gz")
    verification = read(regular(directory / "verification.json"))
    protocol = read(regular(directory / "protocol.json"))
    summary = read(regular(directory / "summary.json"))
    manifest = read(manifest_path)
    repair = validated_repair(manifest)
    stability = validated_stability(manifest)
    require(entry.get("reused_existing_result") is False, f"{name}: v3 forbids imported historical scores")
    require(protocol.get("protocol_version") == 5, f"{name}: v3 protocol version 5 is required")
    for label, evidence in (("protocol", protocol), ("verification", verification)):
        require(evidence.get("protocol_version") == 5, f"{name}: {label} protocol version 5 is required")
        require(evidence.get("numerical_repair") == repair and evidence.get("numerical_repair_sha256") == digest(repair),
                f"{name}: {label} numerical repair identity differs; mixed versions are forbidden")
        require(evidence.get("training_stability") == stability and evidence.get("training_stability_sha256") == digest(stability),
                f"{name}: {label} training stability identity differs; mixed policies are forbidden")
    require(verification.get("status") == "passed", f"{name}: independent verification must pass")
    result_hash = sha(directory / "results.json.gz")
    require(verification.get("results_sha256") == result_hash, f"{name}: result changed since verification")
    require(verification.get("protocol_sha256") == digest(protocol), f"{name}: protocol changed since verification")
    require(protocol.get("task") == name and not protocol.get("smoke", True) and protocol.get("limit_train") == 0,
            f"{name}: full, non-smoke task protocol required")
    require(len(protocol.get("member_seed_offsets", [])) == 3, f"{name}: three refit members required")
    require(verification.get("task") == name and summary.get("task") == name, f"{name}: task identities differ")
    require(summary.get("test_samples") == entry["n_samples"], f"{name}: incomplete sample count")
    require(summary.get("protocol_sha256") == digest(protocol), f"{name}: summary protocol differs")
    folds_checked = verification.get("folds", [])
    require(len(folds_checked) == 5 and {row.get("fold") for row in folds_checked} == set(range(5))
            and all(row.get("checks_passed") is True for row in folds_checked), f"{name}: all five independent fold checks required")
    fingerprints = verification.get("artifact_sha256")
    require(isinstance(fingerprints, dict) and bool(fingerprints), f"{name}: missing independent artifact fingerprints")
    for relative, expected in fingerprints.items():
        require(sha(artifact_path(directory, relative)) == expected, f"{name}: verified artifact changed: {relative}")
    required = {"protocol.json", "summary.json"}
    for fold in range(5):
        required.update(f"fold_{fold}/{item}.json" for item in ("split", "stage_one", "selection", "completed", "predictions"))
        for phase in ("search", "refit"):
            required.update(str(path.relative_to(directory)) for path in (directory / f"fold_{fold}" / phase).glob("*/*.json"))
    require(required <= set(fingerprints), f"{name}: incomplete independently verified evidence: {sorted(required - set(fingerprints))}")
    plan_path = artifact_path(manifest_path.parent, entry["plan_path"])
    require(sha(plan_path) == entry["plan_sha256"], f"{name}: declared task plan changed")
    plan = read(plan_path)
    require(protocol.get("declared_plan") == plan and protocol.get("declared_plan_sha256") == digest(plan),
            f"{name}: run did not use the frozen declared task plan")
    require(plan.get("numerical_repair") == repair and plan.get("numerical_repair_sha256") == digest(repair),
            f"{name}: task plan does not declare the same numerical repair")
    require(plan.get("training_stability") == stability and plan.get("training_stability_sha256") == digest(stability),
            f"{name}: task plan does not declare the same training stability")
    require(verification.get("plan_file_sha256") == entry["plan_sha256"], f"{name}: verification used another task plan")
    require(verification.get("declared_plan_sha256") == digest(plan), f"{name}: verified canonical plan differs")
    require(protocol.get("raw_dataset_sha256") == entry["raw_dataset_sha256"], f"{name}: raw dataset differs from declared cache")
    require(protocol["execution"]["device"] == entry["device"], f"{name}: undeclared execution device")
    require(type(entry.get("threads")) is int and entry["threads"] > 0, f"{name}: declared positive execution threads required")
    require(protocol["execution"].get("threads") == entry.get("threads"), f"{name}: undeclared execution threads")
    for key in ("n_samples", "input_type", "task_type", "unit"):
        require(protocol["task_metadata"][key] == entry[key], f"{name}: metadata differs: {key}")
    require(protocol.get("runner_sha256") == sha(regular(HERE / "run_task.py")) == verification.get("runner_sha256"),
            f"{name}: current reproducible runner source differs")
    require(verification.get("verifier_sha256") == sha(regular(HERE / "verify_task.py")), f"{name}: verifier source differs")
    require(set(result.get("tasks", {})) == {name}, f"{name}: source result must contain only its own task")
    task_result = result["tasks"][name]
    folds = task_result["results"]
    require(set(folds) == {f"fold_{fold}" for fold in range(5)}, f"{name}: missing/extra folds")
    require([row.get("fold") for row in summary.get("folds", [])] == list(range(5)), f"{name}: incomplete summary folds")
    all_ids = []
    for fold in range(5):
        data = folds[f"fold_{fold}"]["data"]
        require(all(isinstance(value, float) and math.isfinite(value) for value in data.values()), f"{name}/{fold}: invalid prediction type or value")
        if entry["task_type"] == "classification":
            require(all(0 <= value <= 1 for value in data.values()), f"{name}/{fold}: positive-class probabilities required")
        all_ids.extend(data)
        require(summary["folds"][fold]["test_scores"] == folds[f"fold_{fold}"]["scores"], f"{name}/{fold}: inconsistent summary scores")
    require(len(all_ids) == len(set(all_ids)) == entry["n_samples"], f"{name}: incomplete/duplicate test coverage")
    if "scores" in verification:
        require(verification["scores"] == summary["scores"], f"{name}: verified score summary changed")
    report = {
        "checks_passed": True, "new_v3_training": True, "reused_existing_result": False,
        "source_run_directory": str(directory), "protocol_version": 5,
        "numerical_repair": repair, "numerical_repair_sha256": digest(repair),
        "training_stability": stability, "training_stability_sha256": digest(stability),
        "results_sha256": result_hash, "verification_sha256": sha(directory / "verification.json"),
        "protocol_sha256": digest(protocol), "runner_sha256": protocol["runner_sha256"],
        "plan_file_sha256": sha(plan_path), "declared_plan_sha256": digest(plan),
        "test_samples": entry["n_samples"], "input_type": entry["input_type"], "task_type": entry["task_type"],
        "unit": entry["unit"], "scores": summary["scores"],
        "raw_dataset_sha256": entry["raw_dataset_sha256"],
    }
    return {"directory": directory, "result": result, "report": report,
            "artifacts": required | set(fingerprints) | {"results.json.gz", "verification.json"}}


def assemble_matbench(inputs, manifest, destination, existing=None):
    """Use the official serializer, validating canonical folds without loading labels."""
    from matbench.bench import MatbenchBenchmark

    if existing is not None:
        benchmark = MatbenchBenchmark.from_file(str(existing))
        for name, item in inputs.items():
            require(benchmark.tasks_map[name].as_dict() == item["result"]["tasks"][name], f"Existing merged result changed task {name}")
        shutil.copy2(existing, destination)
    else:
        benchmark = MatbenchBenchmark(autoload=False)
        for name, item in inputs.items():
            source = MatbenchBenchmark.from_file(str(item["directory"] / "results.json.gz"))
            require(source.is_valid and source.is_recorded, f"{name}: official result validation failed")
            benchmark.tasks_map[name] = source.tasks_map[name]
        benchmark.add_metadata({
            "algorithm": manifest["algorithm"], "authors": manifest["authors"],
            "issue": manifest["issue"], "issue_relation": "Relates to #116",
            "suite_manifest": manifest,
            "prior_test_exposure": manifest["prior_test_exposure"],
            "numerical_repair": manifest["numerical_repair"],
            "numerical_repair_sha256": manifest["numerical_repair_sha256"],
            "training_stability": manifest["training_stability"],
            "training_stability_sha256": manifest["training_stability_sha256"],
            "uniform_training_stability": True,
            "current_score_policy": "All 13 tasks were rerun under one scatter repair and one training stability policy. No v2 or dielectric-only recovery results are imported or selected by performance.",
            "individual_benchmark_metadata": {name: item["result"].get("user_metadata", {}) for name, item in inputs.items()},
        })
        require(not benchmark.validate() and benchmark.is_valid and benchmark.is_complete and benchmark.is_recorded,
                "All-task benchmark failed official structural validation")
        benchmark.to_file(str(destination))
    restored = MatbenchBenchmark.from_file(str(destination))
    require(not restored.validate() and restored.is_valid and restored.is_complete and restored.is_recorded,
            "Merged benchmark failed official readback validation")
    raw = read_result(destination)
    require(set(raw["tasks"]) == EXPECTED_NAMES, "Combined result has missing/extra tasks")
    for name, item in inputs.items():
        require(raw["tasks"][name] == item["result"]["tasks"][name], f"Merge altered saved task data: {name}")


def copy(source, destination):
    regular(source)
    require(source.suffix not in (".pt", ".pth", ".tar", ".pkl", ".pickle"), "Checkpoints do not belong in the lightweight merge")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def merge(tasks_root, output, manifest_path, runtime=None):
    manifest = read(regular(manifest_path))
    require(manifest.get("protocol_version") == 5 and manifest.get("homogeneous_training_profile") is True,
            "The suite manifest must declare one homogeneous protocol-5 training policy")
    entries = manifest.get("tasks", [])
    require(len(entries) == 13 and {row.get("name") for row in entries} == EXPECTED_NAMES,
            "Suite manifest must declare exactly all 13 unique Matbench tasks")
    require(all(row.get("reused_existing_result") is False for row in entries), "All 13 v3 tasks must be new; historical imports are forbidden")
    repair = validated_repair(manifest)
    stability = validated_stability(manifest)
    inputs = {}
    # Shared locks reject a task still actively writing its evidence. No files
    # are created by these locks. Historical run directories are never opened.
    with contextlib.ExitStack() as stack:
        for entry in entries:
            directory = tasks_root / entry["name"]
            regular(directory / "results.json.gz")
            lock_path = directory / ".run.lock"
            if lock_path.exists():
                lock = stack.enter_context(regular(lock_path).open("r"))
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            inputs[entry["name"]] = audit_input(entry, directory, manifest_path)
        input_identity = {"manifest_sha256": sha(manifest_path),
                          "tasks": {name: item["report"] for name, item in inputs.items()}}
        fingerprint = digest(input_identity)
        existing = None
        if output.exists() and any(output.iterdir()):
            old = read(regular(output / "merge_manifest.json"))
            require(old.get("input_fingerprint") == fingerprint, "Existing merge belongs to different verified inputs")
            existing = regular(output / "results.json.gz")
            old_report = read(regular(output / "verification.json"))
            require(old_report.get("status") == "passed" and sha(existing) == old_report.get("results_sha256"), "Existing merged result changed")
        # A partially complete or failed suite has returned above without ever
        # creating the output directory or combined result artifact.
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{output.name}-merge-", dir=output.parent) as temporary:
            stage = Path(temporary)
            assemble_matbench(inputs, manifest, stage / "results.json.gz", existing)
            for name, item in inputs.items():
                for relative in sorted(item["artifacts"]):
                    copy(artifact_path(item["directory"], relative), stage / "tasks" / name / relative)
                for optional in ("status.json", "last_error.json"):
                    if (item["directory"] / optional).is_file():
                        copy(item["directory"] / optional, stage / "tasks" / name / optional)
                for invocation in sorted((item["directory"] / "invocations").glob("*.json")):
                    copy(invocation, stage / "tasks" / name / "invocations" / invocation.name)
            copy(manifest_path, stage / "plan.json")
            for entry in entries:
                copy(artifact_path(manifest_path.parent, entry["plan_path"]), stage / entry["plan_path"])
            for name in ("dataset_manifest.json", "code_manifest.json", "prior_experiments.json", "numerical_repair_identity.json", "training_stability_identity.json"):
                if (manifest_path.parent / name).is_file():
                    copy(manifest_path.parent / name, stage / name)
            for name in ("launch_identity.json", "timing_estimate.json"):
                if (tasks_root / name).is_file():
                    copy(tasks_root / name, stage / name)
            rerun_provenance = {"new_v3_task_count": 13, "reused_prior_task_count": 0,
                                "numerical_repair": repair, "numerical_repair_sha256": digest(repair),
                                "training_stability": stability, "training_stability_sha256": digest(stability),
                                "uniform_training_stability": True,
                                "prior_test_exposure": manifest["prior_test_exposure"],
                                "current_score_policy": "Every task, including experimental gap, is a v3 rerun. No best-of-old-and-new score selection."}
            write(stage / "merge_manifest.json", {
                "schema_version": 1, "input_fingerprint": fingerprint,
                "manifest_sha256": sha(manifest_path), "tasks": input_identity["tasks"],
                "rerun_provenance": rerun_provenance,
                "runtime_policy": "runtime.json and later checks are mutable postprocessing metadata and are excluded from the scientific artifact fingerprint map.",
            })
            write(stage / "summary.json", {
                "algorithm": manifest["algorithm"], "task_count": 13, "fold_count": 65,
                "test_samples_across_tasks": sum(row["n_samples"] for row in entries),
                "tasks": {name: item["report"] for name, item in inputs.items()},
                "rerun_provenance": rerun_provenance,
            })
            report = {
                "status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(),
                "task_count": 13, "fold_count": 65, "results_sha256": sha(stage / "results.json.gz"),
                "input_fingerprint": fingerprint, "manifest_sha256": sha(manifest_path),
                "merger_sha256": sha(__file__), "tasks": input_identity["tasks"],
                "numerical_repair": repair, "numerical_repair_sha256": digest(repair),
                "training_stability": stability, "training_stability_sha256": digest(stability),
                "uniform_training_stability": True,
                "rerun_provenance": rerun_provenance,
                "artifact_sha256": {str(path.relative_to(stage)): sha(path) for path in sorted(stage.rglob("*.json"))},
                "checks": ["all 13 new protocol-5 tasks and 65 folds", "identical scatter and training-stability policies/source fingerprints for every task", "verified source/plan/data/result/evidence fingerprints", "finite regression values and classification probabilities", "original v3 task data unchanged after merge", "v2 and dielectric-only recovery imports forbidden", "official Matbench structural validation and saved-file readback"],
            }
            write(stage / "verification.json", report)
            if runtime is not None:
                copy(regular(runtime), stage / "runtime.json")
            output.mkdir(exist_ok=True)
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    target = output / path.relative_to(stage)
                    require(not target.is_symlink(), f"Refusing to replace symlink: {target}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(path, target)
    return {"status": "passed", "output": str(output), "task_count": 13, "fold_count": 65,
            "results_sha256": sha(output / "results.json.gz"), "input_fingerprint": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", "--plan", dest="manifest", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(args.tasks_root.resolve(), args.output.resolve(),
                           args.manifest.resolve(), args.runtime.resolve() if args.runtime else None), indent=2))


if __name__ == "__main__":
    main()
