"""Reproducible evaluation runner for SimPhys v1.0.0 on all four composition-only Matbench v0.1 tasks.

Source repository : https://github.com/simoje/SimPhys (release v1.0.0, commit 25f2528a4ce6e071f7fc1ff3b7a2f2cbc70209ba)
License           : MIT
Backbone          : TabICLv2 (BSD-3-Clause; tabicl==2.2.1 default checkpoints:
                    tabicl-classifier-v2-20260212.ckpt, tabicl-regressor-v2-20260212.ckpt)
Verified Matbench : materialsproject/matbench @ 102cff4f2765abf6222348b98e65f65957b6e77e

Usage:
    # Reproduce all four composition-only tasks (writes reproduced_results.json.gz by default)
    python run_simphys.py --device cuda

    # Reproduce a single task or subset without touching the submitted results.json.gz
    python run_simphys.py --tasks matbench_steels matbench_expt_gap --device cuda
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List

SUBMISSION_DIR = Path(__file__).resolve().parent
MATBENCH_REPO_ROOT = SUBMISSION_DIR.parents[1]

# When run from inside a materialsproject/matbench checkout, prefer the repository's
# upstream `matbench` package over any older PyPI `matbench==0.6` installed in site-packages.
if (
    (MATBENCH_REPO_ROOT / "matbench" / "data_ops.py").is_file()
    and (MATBENCH_REPO_ROOT / "matbench" / "leaderboard.py").is_file()
):
    repo_root_str = str(MATBENCH_REPO_ROOT)
    if repo_root_str in sys.path:
        sys.path.remove(repo_root_str)
    sys.path.insert(0, repo_root_str)

if str(SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_DIR))

import matbench
from matbench.bench import MatbenchBenchmark
from matbench.constants import CLF_KEY
from matbench.data_ops import score_array
from matbench.task import MatbenchTask

from tasks import run_expt_gap, run_expt_is_metal, run_glass, run_steels

warnings.filterwarnings("ignore", category=UserWarning)

VERIFIED_MATBENCH_COMMIT = "102cff4f2765abf6222348b98e65f65957b6e77e"

ALL_TASKS: List[str] = [
    "matbench_steels",
    "matbench_glass",
    "matbench_expt_is_metal",
    "matbench_expt_gap",
]


def verify_upstream_matbench() -> None:
    """Fail fast if an outdated PyPI matbench==0.6 (without probability ROC-AUC or unload) is loaded."""
    issues: List[str] = []

    if not hasattr(MatbenchTask, "unload"):
        issues.append("MatbenchTask.unload() is missing")

    try:
        from matbench.leaderboard import prepare_classification_scores  # noqa: F401
    except Exception:
        issues.append("matbench.leaderboard.prepare_classification_scores is unavailable")

    try:
        # Upstream probability scoring ranks [0.1, 0.4, 0.3, 0.9] -> ROC-AUC = 1.0;
        # legacy PyPI matbench==0.6 binarizes at >0.5 first -> ROC-AUC = 0.75.
        probe = score_array([False, True, False, True], [0.1, 0.4, 0.3, 0.9], CLF_KEY)
        if not math.isclose(float(probe["rocauc"]), 1.0, abs_tol=1e-12):
            issues.append(
                f"score_array binarizes probabilities before ROC-AUC (probe={probe['rocauc']:.4f}, expected 1.0)"
            )
    except Exception as exc:
        issues.append(f"classification scoring probe failed: {exc}")

    if issues:
        loaded_from = getattr(matbench, "__file__", "<unknown>")
        raise RuntimeError(
            "Incompatible legacy `matbench` package detected at "
            f"{loaded_from} ({'; '.join(issues)}). "
            "SimPhys requires upstream materialsproject/matbench with continuous probability "
            "ROC-AUC scoring and task.unload(). Run from a materialsproject/matbench checkout "
            "or install the verified upstream commit:\n"
            f"  python -m pip install --no-deps \"git+https://github.com/materialsproject/matbench.git@{VERIFIED_MATBENCH_COMMIT}\""
        )


def ensure_gzip_json(path: Path) -> None:
    """Guarantee `path` is valid gzip-compressed JSON and verify round-trip decoding."""
    raw = path.read_bytes()
    if not raw.startswith(b"\x1f\x8b"):
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(raw)
    with gzip.open(path, "rb") as fh:
        json.loads(fh.read().decode("utf-8"))


def main() -> None:
    verify_upstream_matbench()

    parser = argparse.ArgumentParser(
        description="Run SimPhys v1.0.0 on composition-only Matbench v0.1 tasks."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_TASKS],
        help="Tasks to evaluate (default: all four composition-only tasks).",
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--inner-n-estimators", type=int, default=8)
    parser.add_argument("--softmax-temperature", type=float, default=0.9)
    parser.add_argument(
        "--out",
        type=Path,
        default=SUBMISSION_DIR / "reproduced_results.json.gz",
        help=(
            "Output path for the reproduced MatbenchBenchmark gzip archive "
            "(defaults to reproduced_results.json.gz so the submitted results.json.gz is never overwritten)."
        ),
    )
    args = parser.parse_args()

    selected_tasks = ALL_TASKS if "all" in args.tasks else list(dict.fromkeys(args.tasks))

    mb = MatbenchBenchmark(subset=selected_tasks, autoload=False)
    mb.add_metadata(
        {
            "algorithm": "SimPhys",
            "version": "1.0.0",
            "commit": "25f2528a4ce6e071f7fc1ff3b7a2f2cbc70209ba",
            "author": "Simoje",
            "repository": "https://github.com/simoje/SimPhys",
            "release_url": "https://github.com/simoje/SimPhys/releases/tag/v1.0.0",
            "backbone": "TabICLv2 (BSD-3-Clause, tabicl==2.2.1)",
            "checkpoints": {
                "classifier": "tabicl-classifier-v2-20260212.ckpt",
                "regressor": "tabicl-regressor-v2-20260212.ckpt",
            },
            "verified_matbench_commit": VERIFIED_MATBENCH_COMMIT,
            "tasks": selected_tasks,
            "n_estimators": int(args.n_estimators),
            "inner_n_estimators": int(args.inner_n_estimators),
        }
    )

    runners: Dict[str, Callable] = {
        "matbench_steels": lambda t: run_steels(
            t,
            device=args.device,
            n_estimators=args.n_estimators,
            output_type="median",
        ),
        "matbench_glass": lambda t: run_glass(
            t,
            device=args.device,
            n_estimators=args.n_estimators,
            inner_n_estimators=args.inner_n_estimators,
            softmax_temperature=args.softmax_temperature,
        ),
        "matbench_expt_is_metal": lambda t: run_expt_is_metal(
            t,
            device=args.device,
            n_estimators=args.n_estimators,
            inner_n_estimators=args.inner_n_estimators,
            softmax_temperature=args.softmax_temperature,
        ),
        "matbench_expt_gap": lambda t: run_expt_gap(
            t,
            device=args.device,
            n_estimators=args.n_estimators,
            inner_n_estimators=args.inner_n_estimators,
        ),
    }

    t0 = time.perf_counter()
    for task_name in selected_tasks:
        print(f"\n=== Running SimPhys v1.0.0 on `{task_name}` (device={args.device}) ===", flush=True)
        task = getattr(mb, task_name)
        task.load()
        runners[task_name](task)
        task.unload()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mb.to_file(str(args.out))
    ensure_gzip_json(args.out)

    print(f"\nSaved verified gzip archive: {args.out} ({args.out.stat().st_size} bytes)", flush=True)
    print(f"Total elapsed time: {(time.perf_counter() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
