"""Run one Halo training job (https://github.com/whitecircle/halo, image public.ecr.aws/whitecircle/halo:blackwell-1.3.0)
on a Modal B200. Used for every split of this submission (see run_fold.sh):

    modal run train_modal.py --method sft --config configs/split1.yaml --name split1 --upload data/split1/train_split1.jsonl

The config uses the volume's paths: datasets under /mnt/halo/data/, output under /mnt/halo/checkpoints/.
Files passed with --upload (space-separated) go to /mnt/halo/data/<file name>. The base model downloads from the
Hugging Face hub inside the job (public, no login) and stays cached in the volume.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

GPU = os.environ.get("BUILDOPS_GPU", "B200")
app = modal.App("matbench-train")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
)
volume = modal.Volume.from_name("buildops-halo", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=75 * 60)  # hard cap: ~$9.4 at B200 $7.49/h
def train(method: str, config_text: str, name: str) -> int:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "configs", "logs", "data"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    if method == "run":
        argv = ["halo", "run", *config_text.split()]
    else:
        cfg = Path("/mnt/halo/configs") / f"{name}.yaml"
        cfg.write_text(config_text)
        argv = ["halo", "launch", method, str(cfg)]
    print("running:", " ".join(argv), flush=True)
    t0 = time.time()
    with open(f"/mnt/halo/logs/{name}.log", "w") as log:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            if "warn" not in line.lower():
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = p.wait()
    print(f"exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    volume.commit()
    return rc


@app.local_entrypoint()
def main(method: str, config: str, name: str, upload: str = ""):
    if upload:
        with volume.batch_upload(force=True) as batch:
            for f in upload.split():
                batch.put_file(f, f"/data/{Path(f).name}")
                print(f"uploaded {f} -> /mnt/halo/data/{Path(f).name}")
    text = config if method == "run" else Path(config).read_text()
    rc = train.remote(method, text, name)
    if rc != 0:
        raise SystemExit(rc)
