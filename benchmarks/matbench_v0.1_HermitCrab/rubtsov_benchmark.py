#!/usr/bin/env python3
"""
Head-to-head with Rubtsov, Kuratov, Dudakov & Korolev (arXiv 2511.03371, "Enhancing composition-based
materials property prediction by cross-modal knowledge transfer"), done BOTH ways on identical rows.
See RUBTSOV_PLAN.md for the reasoning. Four sub-commands:

  prepare   builds every benchmark as text CSVs (their exact composition encoding) + leakage flags
              snumat_hse          their own SNUMAT-HSE split (from their GitHub repo)          -> Way B
              matbench_expt_gap   Matbench experimental gaps, official 5-fold CV (optional)     -> Way B
              ours_t3 / ours_t2   our test rows of Tier 3 / Tier 2, same order as step 2        -> Way A
  text      fine-tunes a chemical language model exactly as in their notebook (ModernBERT,
            L1 loss, lr 3e-5, 30 epochs, batch 64, warm-up 10 %, best epoch on val loss)
              --model korolewadim/multimat-modernbert   = their imKT model (the method to beat)
              --model m3rg-iitd/matscibert              = text baseline without their transfer
  student   fine-tunes OUR CrabNet (stage A, or any distilled step-2 run) on a benchmark's train split,
            Tier-3 head, L1 loss, best epoch on val MAE
  report    MAE tables (mean ± sd over seeds), full test and leak-free subset, paired bootstrap CIs

Environments: `prepare`, `student`, `report` run in alignn_train. `text` needs transformers>=4.48
(ModernBERT); easiest in its own env -- see RUBTSOV_PLAN.md, step 0.

Examples (from <project>/scripts). Matbench only, no other repository needed:
    python3 ../rubtsov/rubtsov_benchmark.py prepare --ours
    python3 ../rubtsov/rubtsov_benchmark.py student --bench matbench_expt_gap --init final_best_s42 --seed 42
Full set of examples (SNUMAT and the text models need their repository):
    git clone https://github.com/korolewadim/multimat-modernbert ~/multimat-modernbert
    python3 ../rubtsov/rubtsov_benchmark.py prepare --repo ~/multimat-modernbert
    python3 ../rubtsov/rubtsov_benchmark.py text    --bench snumat_hse --seed 42           (rubtsov env)
    python3 ../rubtsov/rubtsov_benchmark.py student --bench snumat_hse --init stageA --seed 42
    python3 ../rubtsov/rubtsov_benchmark.py student --bench snumat_hse --init final_best_s42 --seed 42
    python3 ../rubtsov/rubtsov_benchmark.py report
"""
import os
import sys
import json
import time
import copy
import argparse
import importlib.util
import warnings
warnings.filterwarnings("ignore", message="No Pauling electronegativity")

import numpy as np
import pandas as pd

BASE_DEFAULT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (rubtsov/..)
OUR_BENCHES = {"ours_t3": 2, "ours_t2": 1, "ours_t1": 0}
TEXT_MODELS = {"korolewadim/multimat-modernbert": "imkt_modernbert", "m3rg-iitd/matscibert": "matscibert",
               "answerdotai/ModernBERT-base": "modernbert_base"}


def here():
    return os.path.dirname(os.path.abspath(__file__))


def scripts_dir(cli):
    for c in [cli, os.getcwd(), os.path.join(here(), "..", "scripts"), os.path.join(BASE_DEFAULT, "scripts")]:
        if c and os.path.exists(os.path.join(c, "step2_align_crabnet_to_alignn.py")):
            return os.path.abspath(c)
    return None


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bench_root(base):
    return os.path.join(base, "models", "rubtsov")


# =============================================================================
# their composition -> text encoding (01_data_processing.ipynb, verbatim logic)
# =============================================================================
def encode_composition(composition, EN):
    _, f = composition.get_integer_formula_and_factor(max_denominator=100)
    composition = composition / f
    d = {k: int(v) for k, v in composition.get_reduced_composition_and_factor()[0].as_dict().items()}
    d = dict(sorted(d.items(), key=lambda el: EN[el[0]]))
    return " ".join(f"{k} {v}" for k, v in d.items())


def to_text(formulas, EN):
    from pymatgen.core import Composition
    out = []
    for f in formulas:
        try:
            c = Composition.ranked_compositions_from_indeterminate_formula(str(f), lock_if_strict=True)[0]
            out.append(encode_composition(c, EN))
        except Exception:
            out.append(None)
    return out


def reduced(f):
    from pymatgen.core import Composition
    try:
        return Composition(str(f)).reduced_formula
    except Exception:
        return None


# =============================================================================
# prepare
# =============================================================================
def cmd_prepare(a):
    sd = scripts_dir(a.scripts_dir)
    if sd is None:
        sys.exit("run from scripts/ (needs step2_align_crabnet_to_alignn.py)")
    s2 = load_module(os.path.join(sd, "step2_align_crabnet_to_alignn.py"), "s2")
    base = s2.BASE_DIR
    root = bench_root(base)
    # --repo (a clone of github.com/korolewadim/multimat-modernbert) is needed only for the SNUMAT
    # benchmark and the text encoding used by their language models. Without it, only the
    # Matbench folds (and our own benches) are written, without the text column; our student
    # reads the formula column only, so its Matbench results are unaffected.
    en_path = os.path.join(a.repo, "ELECTRONEGATIVITIES.json") if a.repo else None
    if a.repo and not os.path.exists(en_path):
        sys.exit("--repo must point to a clone of github.com/korolewadim/multimat-modernbert "
                 "(needs ELECTRONEGATIVITIES.json and data/snumat_bg_hse)")
    EN = json.load(open(en_path)) if a.repo else None

    # our training/validation compositions (all tiers) for the leakage flags
    print("[prepare] reading our splits for the leakage check ...")
    ours = {}
    for sp in ("train", "val"):
        df = pd.read_csv(s2.MASTER_FILES[sp], usecols=[s2.FORMULA_COLUMN, s2.TIER_COLUMN], low_memory=False)
        df["_t"] = df[s2.TIER_COLUMN].map(lambda v: s2.TIER_MAP.get(str(v).strip().upper()))
        uniq = df[s2.FORMULA_COLUMN].dropna().astype(str).unique()
        red = dict(zip(uniq, map(reduced, uniq)))
        df["_red"] = df[s2.FORMULA_COLUMN].astype(str).map(red)
        ours[sp] = {"any": set(df["_red"].dropna()), "t3": set(df.loc[df["_t"] == 2, "_red"].dropna())}

    def flags(df):
        r = df["formula"].astype(str).map(reduced)
        df["in_our_train"] = r.isin(ours["train"]["any"])
        df["in_our_train_t3"] = r.isin(ours["train"]["t3"])
        df["in_our_val"] = r.isin(ours["val"]["any"])
        df["leak_free"] = ~(df["in_our_train"] | df["in_our_val"])
        return df

    def write(name, parts):
        d = os.path.join(root, name, "data")
        os.makedirs(d, exist_ok=True)
        for sp, df in parts.items():
            df = df.copy()
            if EN is not None:
                df["composition"] = to_text(df["formula"], EN)
                bad = df["composition"].isna().sum()
                df = df.dropna(subset=["composition", "label"]).reset_index(drop=True)
            else:
                bad = 0
                df = df.dropna(subset=["label"]).reset_index(drop=True)
            df.to_csv(os.path.join(d, f"{sp}.csv"), index=False)
            msg = f"  {name}/{sp}: {len(df):,} rows" + (f" ({bad} unencodable dropped)" if bad else "")
            if "leak_free" in df:
                msg += (f" | in our train: {df['in_our_train'].mean():.1%} (Tier-3 rows: {df['in_our_train_t3'].mean():.1%})"
                        f" | leak-free: {df['leak_free'].sum():,}")
            print(msg)

    if a.repo:
        # 1. their SNUMAT-HSE split
        sn = os.path.join(a.repo, "data", "snumat_bg_hse")
        parts = {}
        for sp in ("train", "val", "test"):
            df = pd.read_csv(os.path.join(sn, f"{sp}.csv")).rename(columns={"prop": "label"})
            df["row_id"] = np.arange(len(df))
            parts[sp] = flags(df[["row_id", "formula", "label"]].copy())
        write("snumat_hse", parts)

    # 2. Matbench expt_gap, official 5-fold CV (KFold shuffle, random_state 18012019), 10 % of train as val
    if a.matbench:
        try:
            from matminer.datasets import load_dataset
            from sklearn.model_selection import KFold
            df = load_dataset("matbench_expt_gap").rename(columns={"composition": "formula", "gap expt": "label"})
            df["row_id"] = np.arange(len(df))
            df = flags(df[["row_id", "formula", "label"]].copy())
            for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=18012019).split(df)):
                rng = np.random.default_rng(k)
                tr = rng.permutation(tr)
                nv = len(tr) // 10
                write(f"matbench_expt_gap_f{k}", {"train": df.iloc[tr[nv:]], "val": df.iloc[tr[:nv]], "test": df.iloc[te]})
        except Exception as e:
            print(f"[prepare] matbench_expt_gap skipped ({e}); needs matminer + internet")

    # 3. our own Tier-3 / Tier-2 rows, exactly the rows and order step 2 evaluates
    if not a.ours:
        print(f"[prepare] written under {root}")
        return
    rb = load_module(os.path.join(here(), "..", "baselines", "run_baselines.py"), "rb")
    data = rb.Data(s2)
    for name, k in OUR_BENCHES.items():
        if name not in a.ours:
            continue
        parts = {}
        for sp in ("train", "val", "test"):
            m = data.tier(sp) == k
            df = pd.DataFrame({"row_id": np.where(m)[0], "formula": data.formulas(sp)[m], "label": data.y(sp)[m]})
            parts[sp] = df
        write(name, parts)
    print(f"[prepare] written under {root}")


# =============================================================================
# text (their training recipe)
# =============================================================================
def cmd_text(a):
    import torch
    import transformers
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
                              DataCollatorWithPadding)
    root = bench_root(a.base)
    tag = a.tag or TEXT_MODELS.get(a.model, os.path.basename(a.model.rstrip("/")))
    benches = expand(root, a.bench)
    for bench in benches:
        out = os.path.join(root, bench, f"{tag}_s{a.seed}")
        if os.path.exists(os.path.join(out, "test_predictions.csv")) and not a.force:
            print(f"[text] {bench}/{tag}_s{a.seed} done already")
            continue
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        tok = AutoTokenizer.from_pretrained(a.model)
        dfs = {sp: pd.read_csv(os.path.join(root, bench, "data", f"{sp}.csv")) for sp in ("train", "val", "test")}

        class DS(torch.utils.data.Dataset):
            def __init__(self, df):
                self.enc = tok(list(df["composition"]), padding=False, max_length=128, truncation=True)
                self.y = df["label"].astype(np.float32).values

            def __len__(self):
                return len(self.y)

            def __getitem__(self, i):
                d = {k: v[i] for k, v in self.enc.items()}
                d["labels"] = float(self.y[i])
                return d

        ds = {sp: DS(df) for sp, df in dfs.items()}
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1, ignore_mismatched_sizes=True)

        class L1Trainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                loss = torch.nn.functional.l1_loss(outputs.logits.view(-1), labels.view(-1).float())
                return (loss, outputs) if return_outputs else loss

        kw = dict(output_dir=os.path.join(out, "hf"), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
                  per_device_eval_batch_size=a.batch_size, save_total_limit=1, warmup_ratio=0.1, learning_rate=a.lr,
                  seed=a.seed, dataloader_num_workers=0, metric_for_best_model="eval_loss", greater_is_better=False,
                  load_best_model_at_end=True, save_strategy="epoch", report_to="none", logging_steps=50,
                  fp16=torch.cuda.is_available() and a.fp16)
        try:
            targs = TrainingArguments(eval_strategy="epoch", **kw)
        except TypeError:
            targs = TrainingArguments(evaluation_strategy="epoch", **kw)
        tk = {"processing_class": tok} if "processing_class" in Trainer.__init__.__code__.co_varnames else {"tokenizer": tok}
        tr = L1Trainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
                       data_collator=DataCollatorWithPadding(tok), **tk)
        print(f"\n[text] {bench}: fine-tuning {a.model} (transformers {transformers.__version__}) "
              f"train {len(ds['train']):,} val {len(ds['val']):,} test {len(ds['test']):,}")
        t0 = time.time()
        tr.train()
        preds = {sp: tr.predict(ds[sp]).predictions.reshape(-1) for sp in ("val", "test")}
        write_preds(out, dfs, preds, {"method": tag, "model": a.model, "seed": a.seed, "runtime_s": time.time() - t0,
                                      "recipe": {"lr": a.lr, "epochs": a.epochs, "batch": a.batch_size}})
        if not a.keep_checkpoints:
            import shutil
            shutil.rmtree(os.path.join(out, "hf"), ignore_errors=True)


def expand(root, bench):
    if bench == "matbench_expt_gap":
        return [f"matbench_expt_gap_f{k}" for k in range(5) if os.path.isdir(os.path.join(root, f"matbench_expt_gap_f{k}"))]
    if not os.path.isdir(os.path.join(root, bench, "data")):
        sys.exit(f"{os.path.join(root, bench, 'data')} missing: run `prepare` first")
    return [bench]


def write_preds(out, dfs, preds, meta):
    os.makedirs(out, exist_ok=True)
    res = dict(meta)
    for sp in ("val", "test"):
        df = dfs[sp].copy()
        df["target"] = df["label"].astype(float)
        df["pred"] = np.asarray(preds[sp], float)
        df["abs_err"] = (df["pred"] - df["target"]).abs()
        df.drop(columns=[c for c in ("label",) if c in df]).to_csv(os.path.join(out, f"{sp}_predictions.csv"), index=False)
        res[f"{sp}_mae"] = float(df["abs_err"].mean())
        if "leak_free" in df:
            res[f"{sp}_mae_leak_free"] = float(df.loc[df["leak_free"].astype(bool), "abs_err"].mean())
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    print(f"[{meta['method']}] val MAE {res['val_mae']:.4f} | TEST MAE {res['test_mae']:.4f}"
          + (f" | leak-free {res['test_mae_leak_free']:.4f}" if "test_mae_leak_free" in res else "") + f"  -> {out}")


# =============================================================================
# student (our CrabNet, fine-tuned on a benchmark)
# =============================================================================
def cmd_student(a):
    import torch
    import torch.nn.functional as F
    sd = scripts_dir(a.scripts_dir)
    s2 = load_module(os.path.join(sd, "step2_align_crabnet_to_alignn.py"), "s2")
    root = bench_root(s2.BASE_DIR)
    dev = s2.DEVICE
    for bench in expand(root, a.bench):
        tag = {"stageA": "crabnet_stageA", "scratch": "crabnet_scratch"}.get(a.init, f"crabnet_{a.init.rsplit('_s', 1)[0]}")
        out = os.path.join(root, bench, f"{tag}_s{a.seed}")
        if os.path.exists(os.path.join(out, "test_predictions.csv")) and not a.force:
            print(f"[student] {bench}/{tag}_s{a.seed} done already")
            continue
        s2.set_seed(a.seed)
        student, _ = s2.build_student_from_checkpoint(allow_extra_keys=True)
        if a.init == "scratch":
            for m in student.modules():
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
        elif a.init != "stageA":
            ck = torch.load(os.path.join(s2.ALIGN_ROOT, a.init, "best.pt"), map_location="cpu", weights_only=False)
            miss, unexp = student.load_state_dict(ck["student_state_dict"], strict=False)
            print(f"[student] initialised from {a.init}/best.pt (epoch {ck.get('epoch')}); missing {len(miss)} keys")
        student = student.to(dev)
        mu, sdv = s2.BG_MEAN, s2.BG_STD
        dfs = {sp: pd.read_csv(os.path.join(root, bench, "data", f"{sp}.csv")) for sp in ("train", "val", "test")}
        enc = {}
        for sp, df in dfs.items():
            P = []
            for f in df["formula"].astype(str):
                try:
                    P.append(s2.parse_formula(f))
                except Exception:
                    P.append(None)
            ok = np.array([p is not None for p in P])
            z = (np.zeros(s2.MAX_ELEMENTS, np.int64), np.zeros(s2.MAX_ELEMENTS, np.float32), np.zeros(s2.MAX_ELEMENTS, bool))
            P = [p if p is not None else z for p in P]
            enc[sp] = (torch.tensor(np.stack([p[0] for p in P])), torch.tensor(np.stack([p[1] for p in P])),
                       torch.tensor(np.stack([p[2] for p in P])),
                       torch.tensor(((df["label"].values - mu) / sdv).astype(np.float32)), ok)
            if (~ok).any():
                print(f"  {bench}/{sp}: {(~ok).sum()} formulas not representable by the student "
                      f"(>{s2.MAX_ELEMENTS} elements or unknown element) -> predicted as the train median")
        head = a.head
        fallback = float(np.median(dfs["train"]["label"]))
        params = [{"params": student.encoder.parameters(), "lr": a.lr_encoder},
                  {"params": student.bandgap_heads.parameters(), "lr": a.lr_head}]
        opt = torch.optim.AdamW(params, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)

        def predict(sp):
            student.eval()
            e, fr, mk, _, ok = enc[sp]
            P = []
            with torch.no_grad():
                for i in range(0, len(e), 2048):
                    o = student(e[i:i + 2048].to(dev), fr[i:i + 2048].to(dev), mk[i:i + 2048].to(dev))[1 + head]
                    P.append(o.float().cpu())
            p = torch.cat(P).numpy() * sdv + mu
            p[~ok] = fallback
            return p

        e, fr, mk, y, ok = enc["train"]
        idx_ok = np.where(ok)[0]
        best, best_state, bad = predict_mae(predict("val"), dfs["val"]), copy.deepcopy(student.state_dict()), 0
        print(f"\n[student] {bench} | init {a.init} | before fine-tuning: val MAE {best:.4f}")
        t0 = time.time()
        for ep in range(1, a.epochs + 1):
            student.train()
            perm = np.random.permutation(idx_ok)
            for i in range(0, len(perm), a.batch_size):
                b = torch.as_tensor(perm[i:i + a.batch_size])
                o = student(e[b].to(dev), fr[b].to(dev), mk[b].to(dev))[1 + head]
                loss = F.l1_loss(o, y[b].to(dev))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                opt.step()
            v = predict_mae(predict("val"), dfs["val"])
            sched.step(v)
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(student.state_dict()), 0
            else:
                bad += 1
            if ep % 10 == 0 or ep == 1:
                print(f"   epoch {ep} val MAE {v:.4f} (best {best:.4f})")
            if bad >= a.patience:
                break
        student.load_state_dict(best_state)
        write_preds(out, dfs, {sp: predict(sp) for sp in ("val", "test")},
                    {"method": tag, "init": a.init, "seed": a.seed, "head": head, "runtime_s": time.time() - t0})


def predict_mae(p, df):
    return float(np.mean(np.abs(p - df["label"].values)))


# =============================================================================
# report
# =============================================================================
def boot_ci(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    bs = np.concatenate([d[r.integers(0, len(d), size=(100, len(d)))].mean(1) for _ in range(n // 100)])
    return np.percentile(bs, [2.5, 97.5])


def cmd_report(a):
    root = bench_root(a.base)
    align = os.path.join(a.base, "models", "alignment")
    lines = ["# Head-to-head with Rubtsov et al. (imKT)", "",
             "MAE in eV, mean ± sd over seeds. Δ vs reference: paired, rows identical; * = 95 % CI excludes 0.", ""]
    benches = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "data"))) if os.path.isdir(root) else []
    groups = {}
    for b in benches:
        groups.setdefault("matbench_expt_gap" if b.startswith("matbench_expt_gap_f") else b, []).append(b)
    for g, bl in groups.items():
        meth = {}
        for b in bl:
            for d in sorted(os.listdir(os.path.join(root, b))):
                p = os.path.join(root, b, d, "test_predictions.csv")
                if os.path.exists(p):
                    m, s = d.rsplit("_s", 1)
                    meth.setdefault(m, {}).setdefault(s, []).append(pd.read_csv(p))
        # Way A: add step-2 runs, restricted to this tier's test rows (same order)
        if g in OUR_BENCHES:
            k = OUR_BENCHES[g]
            for run in a.runs:
                p = os.path.join(align, run, "test_predictions.csv")
                if not os.path.exists(p):
                    p = os.path.join(a.base, "models", "baselines", run, "test_predictions.csv")
                if os.path.exists(p):
                    df = pd.read_csv(p)
                    df = df[df["tier"] == f"TIER_{k + 1}"].reset_index(drop=True)
                    m, s = run.rsplit("_s", 1)
                    meth.setdefault("ours:" + m, {}).setdefault(s, []).append(df)
        if not meth:
            continue
        # one concatenated frame per (method, seed): folds of matbench are concatenated (= official CV mean)
        cat = {m: {s: pd.concat(v, ignore_index=True) for s, v in ss.items()} for m, ss in meth.items()}
        ref = a.ref if a.ref in cat else ("imkt_modernbert" if "imkt_modernbert" in cat else sorted(cat)[0])
        def refdf(s, ref=ref):
            return cat[ref][s] if s in cat[ref] else next(iter(cat[ref].values()))

        has_lf = all("leak_free" in next(iter(ss.values())) for ss in cat.values())
        lines += [f"## {g}" + ("  (our own Tier-%d test rows)" % (OUR_BENCHES[g] + 1) if g in OUR_BENCHES else ""),
                  "", f"reference: **{ref}**", ""]
        hdr = "| method | seeds | test MAE | Δ vs ref (seed-paired) |" + (" leak-free MAE | Δ leak-free |" if has_lf else "")
        lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
        rows = []
        for m, ss in cat.items():
            maes = [df["abs_err"].mean() for df in ss.values()]
            cells = [m, str(len(ss)), f"{np.mean(maes):.4f}" + (f" ± {np.std(maes, ddof=1):.4f}" if len(maes) > 1 else "")]
            for sub in ([None, "lf"] if has_lf else [None]):
                ds = []
                for s, df in ss.items():
                    rdf = refdf(s)
                    if len(rdf) != len(df) or not np.allclose(rdf["target"].values, df["target"].values, atol=1e-5):
                        continue
                    msk = np.ones(len(df), bool) if sub is None else df["leak_free"].astype(bool).values
                    ds.append(df["abs_err"].values[msk] - rdf["abs_err"].values[msk])
                if sub == "lf":
                    cells.append(f"{np.mean([df.loc[df['leak_free'].astype(bool), 'abs_err'].mean() for df in ss.values()]):.4f}")
                if m == ref or not ds:
                    cells.append("—")
                    continue
                d = np.concatenate(ds)
                lo, hi = boot_ci(d)
                refm = np.mean(np.concatenate([refdf(s)["abs_err"].values
                                               [np.ones(len(df), bool) if sub is None else df["leak_free"].astype(bool).values]
                                               for s, df in ss.items()]))
                cells.append(f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]{'*' if lo > 0 or hi < 0 else ''} ({100 * d.mean() / refm:+.1f} %)")
            rows.append((np.mean(maes), "| " + " | ".join(cells) + " |"))
        lines += [r for _, r in sorted(rows)] + [""]
    if len(lines) <= 4:
        sys.exit("nothing to report yet: run prepare / text / student first")
    txt = "\n".join(lines)
    open(os.path.join(root, "RUBTSOV_REPORT.md"), "w").write(txt + "\n")
    print(txt)
    print(f"\nwritten {os.path.join(root, 'RUBTSOV_REPORT.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--repo", default=None, help="clone of github.com/korolewadim/multimat-modernbert "
                   "(only for the SNUMAT benchmark and the text models; not needed for Matbench)")
    p.add_argument("--matbench", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ours", nargs="*", default=["ours_t3", "ours_t2"])
    p.add_argument("--scripts_dir", default=None)
    t = sub.add_parser("text")
    t.add_argument("--bench", required=True)
    t.add_argument("--model", default="korolewadim/multimat-modernbert")
    t.add_argument("--tag", default=None)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--batch_size", type=int, default=64)
    t.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False,
                   help="their notebook trains in fp32; --fp16 is faster but not their recipe")
    t.add_argument("--keep_checkpoints", action="store_true")
    t.add_argument("--base", default=BASE_DEFAULT)
    t.add_argument("--force", action="store_true")
    s = sub.add_parser("student")
    s.add_argument("--bench", required=True)
    s.add_argument("--init", default="stageA", help="stageA | scratch | <step-2 run name, e.g. final_best_s42>")
    s.add_argument("--head", type=int, default=2, help="0/1/2 = Tier-1/2/3 head to fine-tune (HSE-like -> 2)")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--epochs", type=int, default=200)
    s.add_argument("--patience", type=int, default=20)
    s.add_argument("--batch_size", type=int, default=128)
    s.add_argument("--lr_encoder", type=float, default=5e-5)
    s.add_argument("--lr_head", type=float, default=5e-4)
    s.add_argument("--scripts_dir", default=None)
    s.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--base", default=BASE_DEFAULT)
    r.add_argument("--ref", default=None, help="reference method (default imkt_modernbert)")
    r.add_argument("--runs", nargs="*", default=[f"{n}_s{s}" for n in ("final_ctrl", "final_best") for s in (42, 43, 44)]
                   + ["crabnet_stageA_s42", "magpie_gbm_fid_s42"],
                   help="step-2 runs / baselines to add to the ours_t* tables")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "text": cmd_text, "student": cmd_student, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
