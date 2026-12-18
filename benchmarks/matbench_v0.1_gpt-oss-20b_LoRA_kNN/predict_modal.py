"""Predict one split's test set with a fine-tuned checkpoint: vLLM (Halo's image) on one Modal H100, greedy decoding,
the training chat template (Halo's jinja-templates/gpt-oss/gpt-oss-multiturn.jinja: empty analysis channel, then the
final answer). For expt_is_metal the first answer token's top-10 log-probs are kept (P(metal) for ROC AUC).

    PROMPTS=data/split1 TEMPLATE=halo/jinja-templates/gpt-oss/gpt-oss-multiturn.jinja \
        modal run predict_modal.py --specs "split1=/mnt/halo/checkpoints/split1/checkpoint-NNN:mt"

Replies go to replies/<tag>/test_<task>.jsonl (input to record.py).
"""
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import os

import modal

HERE = Path(__file__).parent
PROMPTS = os.environ.get("PROMPTS", "data/split0")  # build_data.py output for this split
TEMPLATE = os.environ["TEMPLATE"]  # Halo's jinja-templates/gpt-oss/gpt-oss-multiturn.jinja
FILES_ALL = ["test_expt_gap", "test_expt_is_metal"]

app = modal.App("matbench-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(TEMPLATE, "/work/gpt-oss-multiturn.jinja")
    .add_local_dir(PROMPTS, "/work/sft", ignore=["*train*", "val_*"])
)
volume = modal.Volume.from_name("buildops-halo", version=2)  # the volume the checkpoints were trained into


def _post(body):
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    err = ""
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:400]
            time.sleep(2)
    return {"error": err}


@app.function(image=image, gpu="H100", cpu=4, memory=65536, volumes={"/mnt/halo": volume},
              timeout=35 * 60)  # hard cap per model ~$2.5
def evaluate(tag: str, model: str, mode: str) -> dict:
    res = {"tag": tag, "model": model, "mode": mode}
    t0 = time.time()
    cmd = ["vllm", "serve", model, "--served-model-name", tag, "--port", "8000", "--max-model-len", "4096",
           "--max-num-seqs", "64", "--gpu-memory-utilization", "0.88"]
    assert mode == "mt", "this submission uses the training template only"
    cmd += ["--chat-template", "/work/gpt-oss-multiturn.jinja"]
    extra, max_tokens = {}, 32
    res["launch"] = cmd
    server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1500:
                res["error"] = "not ready after 1500 s"
                res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
                server.kill()
                return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    keep = Path("/mnt/halo/matbench_replies") / tag
    keep.mkdir(parents=True, exist_ok=True)
    for name in [n for n in FILES_ALL if Path(f"/work/sft/{n}.jsonl").exists()]:
        items = [json.loads(line) for line in open(f"/work/sft/{name}.jsonl")]

        clf = "is_metal" in name

        def one(it):
            lp = {"logprobs": True, "top_logprobs": 10} if (clf and mode == "mt") else {}
            r = _post({"model": tag, "messages": it["messages"], "temperature": 0, "top_p": 1,
                       "max_tokens": max_tokens, "seed": 0, **extra, **lp})
            if "error" in r:
                return {"id": it["id"], "error": r["error"]}
            ch = r["choices"][0]
            o = {"id": it["id"], "content": ch["message"].get("content"), "finish": ch.get("finish_reason"),
                 "usage": r.get("usage")}
            if lp:  # first answer token's alternatives: P(metal) for Matbench's ROC AUC
                try:
                    o["first_top_logprobs"] = {t["token"]: t["logprob"] for t in ch["logprobs"]["content"][0]["top_logprobs"]}
                except Exception:  # noqa: BLE001
                    o["first_top_logprobs"] = None
            return o

        with ThreadPoolExecutor(64) as ex:
            out = list(ex.map(one, items))
        text = "\n".join(json.dumps(o) for o in out) + "\n"
        (keep / f"{name}.jsonl").write_text(text)
        volume.commit()
        res[name] = text
    res["total_s"] = round(time.time() - t0)
    server.terminate()
    return res


@app.local_entrypoint()
def main(specs: str):
    jobs = []
    for s in specs.split(","):
        tag, rest = s.split("=", 1)
        model, mode = rest.rsplit(":", 1)
        jobs.append((tag, model, mode))
    calls = [evaluate.spawn(*j) for j in jobs]
    for (tag, _, _), c in zip(jobs, calls):
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print(tag, "EXCEPTION", repr(e)[:600])
            continue
        d = HERE / "replies" / tag
        d.mkdir(parents=True, exist_ok=True)
        if "error" in res:
            print(tag, "ERROR", res["error"])
            (d / "vllm_tail.txt").write_text(res.get("vllm_tail", ""))
            print(res.get("vllm_tail", "")[-2500:])
            continue
        for name in FILES_ALL:
            if name in res:
                (d / f"{name}.jsonl").write_text(res[name])
        print(f"{tag}: ready {res['ready_s']} s, total {res['total_s']} s")
