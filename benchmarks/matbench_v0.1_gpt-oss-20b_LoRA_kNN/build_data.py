"""Fine-tuning data and test prompts for one Matbench split: the chemical formula plus that split's own training data.

    python3 build_data.py DATA_DIR OUT_DIR --fold K

DATA_DIR holds Matbench's own files: matbench_expt_gap.json.gz, matbench_expt_is_metal.json.gz, matbench_glass.json.gz,
matbench_steels.json.gz (as downloaded by matminer / matbench) and matbench_v0.1_validation.json (the official splits).

One model is trained per split on four Matbench composition tasks mixed together (expt_gap, expt_is_metal, glass,
steels), each from that split's training rows only.

Prompt: the formula, then the 10 most similar training compositions of the same task (L1 distance between element
fractions) with their measured values, then the question. Answers: band gap as a number with 2 decimals, metal as
"metal" / "non-metal".

Leakage rules:
  - no training row of any task has a composition that is in the test set of expt_gap or expt_is_metal for this split
    (the two tasks share compositions, so each one's test set is removed from the other's training rows too), nor one
    that repeats in its own task's test set;
  - neighbours come only from the same task's training rows (never validation or test); a row never sees itself;
  - validation slice (to pick the recipe and epoch count on split 0): expt_gap / expt_is_metal training compositions
    with sha256(key) % 10 == 0; held out from training.
"""
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

K = 10
SYSTEM = "You are a materials scientist. Answer with the requested value only."
TASKS = {
    # task: (matbench name, id prefix, question, answer formatter)
    "expt_gap": ("matbench_expt_gap", "mb-expt-gap",
                 "What is the experimentally measured band gap of {c}, in eV? Metals have a band gap of 0. "
                 "Reply with one number.", lambda y: f"{y:.2f}"),
    "expt_is_metal": ("matbench_expt_is_metal", "mb-expt-is-metal",
                      "Is {c} a metal or a non-metal, judged by its experimentally measured band gap? "
                      "Reply with one word: metal or non-metal.", lambda y: "metal" if y else "non-metal"),
    "glass": ("matbench_glass", "mb-glass",
              "Can the alloy {c} form a metallic glass (full bulk glass formation)? Reply with one word: yes or no.",
              lambda y: "yes" if y else "no"),
    "steels": ("matbench_steels", "mb-steels",
               "What is the yield strength of the steel with composition {c}, in MPa? Reply with one number.",
               lambda y: f"{y:.0f}"),
}


def parse_formula(f: str) -> dict:
    """Parse formulas like 'Ag0.5Ge1Pb1.75S4' or 'Ag(W3Br7)2' into {element: fraction}."""
    tokens = re.findall(r"([A-Z][a-z]?|\(|\)|\[|\]|\d*\.?\d+)", f)
    stack = [{}]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in "([":
            stack.append({})
        elif t in ")]":
            grp = stack.pop()
            mult = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[i + 1]):
                mult = float(tokens[i + 1]); i += 1
            for el, n in grp.items():
                stack[-1][el] = stack[-1].get(el, 0) + n * mult
        elif re.fullmatch(r"[A-Z][a-z]?", t):
            n = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[i + 1]):
                n = float(tokens[i + 1]); i += 1
            stack[-1][t] = stack[-1].get(t, 0) + n
        i += 1
    comp = stack[0]
    tot = sum(comp.values())
    return {el: n / tot for el, n in comp.items()}


def key(f):
    return tuple(sorted((el, round(x, 4)) for el, x in parse_formula(f).items()))


def l1(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in sorted(set(a) | set(b)))


def load(data_dir, task, fold, splits):
    name, prefix = TASKS[task][0], TASKS[task][1]
    d = json.load(gzip.open(data_dir / f"{name}.json.gz"))
    nz = len(str(len(d["data"])))
    rows = {f"{prefix}-{i + 1:0{nz}d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
    f = splits[name][f"fold_{fold}"]
    return {"train": [(m, *rows[m]) for m in f["train"]], "test": [(m, *rows[m]) for m in f["test"]]}


def main(data_dir, out, fold):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.load(open(data_dir / "matbench_v0.1_validation.json"))["splits"]
    data = {t: load(data_dir, t, fold, splits) for t in TASKS}
    pair = ["expt_gap", "expt_is_metal"]
    own_test = {t: {key(c) for _, c, _ in data[t]["test"]} for t in TASKS}
    all_test = own_test["expt_gap"] | own_test["expt_is_metal"]

    def is_val(c):
        return key(c) not in all_test and int(hashlib.sha256(json.dumps(key(c)).encode()).hexdigest(), 16) % 10 == 0

    def user_text(task, c, shots):
        ex = "\n".join(f"{nc}: {TASKS[task][3](ny)}" for nc, ny in shots)
        return f"Composition: {c}\nMeasured values for similar compounds:\n{ex}\n\n{TASKS[task][2].format(c=c)}"

    train_rows, manifest = [], {"fold": fold, "tasks": {}}
    for task in TASKS:
        tr = [r for r in data[task]["train"] if key(r[1]) not in all_test and key(r[1]) not in own_test[task]]
        dropped = len(data[task]["train"]) - len(tr)
        val = [r for r in tr if is_val(r[1])] if task in pair else []
        if task in pair:
            tr = [r for r in tr if not is_val(r[1])]
        pool = [(m, c, y, parse_formula(c)) for m, c, y in tr]

        def shots_for(c, exclude=None):
            f = parse_formula(c)
            nb = sorted((p for p in pool if p[0] != exclude), key=lambda p: (l1(f, p[3]), p[0]))[:K]
            return [(nc, ny) for _, nc, ny, _ in reversed(nb)]

        for m, c, y in tr:
            train_rows.append({"messages": [{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": user_text(task, c, shots_for(c, m))},
                                            {"role": "assistant", "content": TASKS[task][3](y)}]})
        if task in pair:
            for split, rows in (("val", val), ("test", data[task]["test"])):
                with open(out / f"{split}_{task}.jsonl", "w") as fh:
                    for m, c, y in rows:
                        fh.write(json.dumps({"id": m, "composition": c, "target": y, "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user_text(task, c, shots_for(c))}]}) + "\n")
        manifest["tasks"][task] = {"train": len(tr), "val": len(val), "dropped": dropped}
    tr_keys = {key(r["messages"][1]["content"].split("\n")[0][len("Composition: "):]) for r in train_rows}
    manifest["leak_train_vs_test"] = len(tr_keys & all_test)  # must be 0
    assert manifest["leak_train_vs_test"] == 0
    random.Random(fold).shuffle(train_rows)
    with open(out / "train.jsonl", "w") as fh:
        for r in train_rows:
            fh.write(json.dumps(r) + "\n")
    manifest["train_total"] = len(train_rows)
    for f in sorted(out.glob("*.jsonl")):
        manifest.setdefault("sha256", {})[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], fold=int(a[a.index("--fold") + 1]) if "--fold" in a else 0)
