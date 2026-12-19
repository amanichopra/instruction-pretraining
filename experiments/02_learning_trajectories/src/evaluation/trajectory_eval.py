"""Benchmark every training snapshot of a run: the per-checkpoint half of the learning-trajectory
study (Implicit Curriculum Hypothesis, Liu et al. 2026, arXiv:2604.08510).

For each snapshot dir (runs_curriculum/s<seed>/<arm>/snapshots/step_XXXXX) this writes
results/curriculum/s<seed>/<arm>/step_XXXXX.json (aggregates) and .items.jsonl.gz (per item).
Already-written snapshots are skipped, so it is resumable.

Three blocks, all API-free:

1. The paper's elemental + compositional task suite (data/elemental/tasks.jsonl, built by
   src/data/prepare_elemental.py), scored the paper's way: greedy generation with up to 50
   new tokens, then exact match of the first non-empty line, case-insensitive (this reproduces
   the authors' own `correct` labels on 100% of their logged items). Extra metrics:
     em_cs      case-sensitive exact match. The paper's case-insensitive rule makes
                uppercase/lowercase tasks trivially passable, so this is the robustness check.
     tf_exact   teacher-forced greedy: every target token is the model's argmax.
     logp_tok   mean log-prob per target token: a smooth metric, informative even while
                exact match is still 0 (Schaeffer et al. 2023).
   Every task runs in two prompt formats, because a single format would favour one arm:
     icl   the paper's prompt verbatim (few-shot "x -> y" / "Input: .. Output:")
     inst  the same prompt in the FineInstructions template
           ("Instruction: <prompt>\\n\\nAnswer:"), i.e. arm B's training format.

2. Zero-shot multiple choice (ARC-e/-c, SciQ, PIQA, HellaSwag, WinoGrande, OpenBookQA, BoolQ,
   LAMBADA) by log-likelihood, raw and instruction formats (src/evaluation/benchmarks.py),
   now with per-item results and p_gold (softmax over length-normalized choice log-likelihoods),
   which moves smoothly before accuracy does.

3. Held-out cross-entropy on both formats' validation streams.
"""
import argparse, gzip, json, math, os, random, sys, time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.evaluation.benchmarks import load_task, score_continuations, DEFAULT_TASKS
from src.evaluation.benchmarks import TEMPLATE_PREFIX, TEMPLATE_MIDDLE
from src.evaluation.perplexity import stream_ce
from src.data.loader import PackedDataset

INST_PREFIX = "Instruction: "
INST_SUFFIX = "\n\nAnswer:"


# ----------------------------------------------------------------------------- elemental suite

def first_line(pred):
    """The authors' preprocess_prediction: strip, then keep the first line."""
    return pred.strip().split("\n")[0].strip() if pred else ""


def wrap(prompt, fmt):
    return prompt if fmt == "icl" else INST_PREFIX + prompt + INST_SUFFIX


class FirstLineStop:
    """Per-row stop once a row has emitted a newline after some non-whitespace text.

    Only the first non-empty line is scored, so everything after it is irrelevant and
    generating it would only cost time. Leading blank lines don't stop a row, because the
    scorer strips them. Equivalent to running all 50 tokens and then truncating.
    """

    def __init__(self, tok, prompt_len, batch):
        V = len(tok)
        has_nl = torch.zeros(V, dtype=torch.bool)
        nonws_before_nl = torch.zeros(V, dtype=torch.bool)
        has_nonws = torch.zeros(V, dtype=torch.bool)
        for t in range(V):
            s = tok.decode([t])
            if "\n" in s:
                has_nl[t] = True
                nonws_before_nl[t] = bool(s.split("\n", 1)[0].strip())
            has_nonws[t] = bool(s.strip())
        self.has_nl, self.nb, self.has_nonws = has_nl, nonws_before_nl, has_nonws
        self.prompt_len = prompt_len
        self.reset(batch)

    def reset(self, batch):
        self.seen = torch.zeros(batch, dtype=torch.bool)

    def to(self, device):
        self.has_nl, self.nb, self.has_nonws = (x.to(device) for x in (self.has_nl, self.nb, self.has_nonws))
        self.seen = self.seen.to(device)
        return self

    def __call__(self, input_ids, scores, **kw):
        if input_ids.shape[1] <= self.prompt_len:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        t = input_ids[:, -1]
        done = self.has_nl[t] & (self.seen | self.nb[t])
        self.seen = self.seen | self.has_nonws[t]
        return done


@torch.no_grad()
def generate_all(model, tok, prompts, device, batch_size, max_new_tokens=50, stop_tables=None):
    """Greedy, left-padded, length-bucketed batch generation. Returns decoded continuations."""
    from transformers import StoppingCriteriaList
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False, truncation=True, max_length=1024 - max_new_tokens).to(device)
        L = enc["input_ids"].shape[1]
        stop = stop_tables
        stop.prompt_len = L
        stop.reset(len(idx)); stop.to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             use_cache=True, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id,
                             stopping_criteria=StoppingCriteriaList([stop]))
        for j, i in enumerate(idx):
            out[i] = tok.decode(gen[j, L:], skip_special_tokens=True)
    return out


def eval_elemental(model, tok, items, device, fmts, batch_size, stop):
    per_item = []
    summary = {}
    for fmt in fmts:
        ctxs = [wrap(it["prompt"], fmt) for it in items]
        t0 = time.time()
        preds = generate_all(model, tok, ctxs, device, batch_size, stop_tables=stop)
        t_gen = time.time() - t0
        # teacher-forced scoring of the (first) gold target
        pairs = [(c, " " + it["alts"][0]) for c, it in zip(ctxs, items)]
        scored = score_continuations(model, tok, pairs, device, batch_size=batch_size)
        agg = defaultdict(lambda: defaultdict(float))
        for it, pred, (lp, n, greedy) in zip(items, preds, scored):
            fl = first_line(pred)
            em = any(fl.lower() == a.strip().lower() for a in it["alts"])
            em_cs = any(fl == a.strip() for a in it["alts"])
            rec = dict(task=it["task"], idx=it["idx"], fmt=fmt, pred=pred[:200], em=em,
                       em_cs=em_cs, tf_exact=greedy, logp=lp, ntok=n)
            per_item.append(rec)
            a = agg[it["task"]]
            a["n"] += 1; a["em"] += em; a["em_cs"] += em_cs; a["tf_exact"] += greedy
            a["logp_tok"] += lp / max(n, 1)
        summary[fmt] = {t: {k: (v if k == "n" else v / a["n"]) for k, v in a.items()}
                        for t, a in agg.items()}
        print(f"    elemental[{fmt}] {len(items)} items, gen {t_gen:.0f}s, "
              f"mean em {sum(v['em'] for v in summary[fmt].values()) / len(summary[fmt]):.3f}",
              flush=True)
    return summary, per_item


# ----------------------------------------------------------------------------- MC benchmarks

def eval_mc(model, tok, task, examples, device, fmt, batch_size):
    pairs, spans = [], []
    for e in examples:
        if e.get("pairs"):
            pairs += list(e["pairs"]); spans.append(len(e["pairs"])); continue
        ctx = e["context"]
        if fmt == "instruction":
            ctx = (TEMPLATE_PREFIX + e["question"] + TEMPLATE_MIDDLE).rstrip()
        pairs += [(ctx, c) for c in e["choices"]]; spans.append(len(e["choices"]))
    scored = score_continuations(model, tok, pairs, device, batch_size)
    off, items = 0, []
    for i, (e, k) in enumerate(zip(examples, spans)):
        sub = scored[off:off + k]; off += k
        if e.get("is_lambada"):
            lp, n, g = sub[0]
            items.append(dict(i=i, acc=g, acc_norm=g, p_gold=math.exp(lp / max(n, 1))))
            continue
        lps = [s[0] for s in sub]
        lpn = [s[0] / max(s[1], 1) for s in sub]
        m = max(lpn)
        z = sum(math.exp(x - m) for x in lpn)
        items.append(dict(i=i, acc=int(max(range(k), key=lambda j: lps[j]) == e["gold"]),
                          acc_norm=int(max(range(k), key=lambda j: lpn[j]) == e["gold"]),
                          p_gold=math.exp(lpn[e["gold"]] - m) / z))
    n = len(items)
    return dict(n=n, acc=sum(x["acc"] for x in items) / n,
                acc_norm=sum(x["acc_norm"] for x in items) / n,
                p_gold=sum(x["p_gold"] for x in items) / n), items


# ----------------------------------------------------------------------------- driver

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshots", nargs="+", required=True, help="snapshot dirs (step_XXXXX)")
    p.add_argument("--out-dir", required=True, help="results/curriculum/s<seed>/<arm>")
    p.add_argument("--tasks-file", default="data/elemental/tasks.jsonl")
    p.add_argument("--max-per-task", type=int, default=100,
                   help="fixed seeded subsample per elemental task (same items at every step)")
    p.add_argument("--elemental-formats", nargs="*", default=["icl", "inst"])
    p.add_argument("--mc-tasks", nargs="*", default=DEFAULT_TASKS)
    p.add_argument("--mc-formats", nargs="*", default=["raw", "instruction"])
    p.add_argument("--mc-limit", type=int, default=1000)
    p.add_argument("--val-bins", nargs="*",
                   default=["pretrain_val=data/tokens/pretrain.val.bin", "sft_val=data/tokens/sft.val.bin"])
    p.add_argument("--val-batches", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--skip", nargs="*", default=[], choices=["elemental", "mc", "val"])
    p.add_argument("--only-tasks", nargs="*", default=None, help="debug: subset of elemental tasks")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    device = a.device
    os.makedirs(a.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    todo = [s.rstrip("/") for s in a.snapshots
            if not os.path.exists(os.path.join(a.out_dir, os.path.basename(s.rstrip("/")) + ".json"))]
    print(f"{len(todo)}/{len(a.snapshots)} snapshots to evaluate -> {a.out_dir}", flush=True)
    if not todo:
        return

    # ---- data, loaded once ----
    rng = random.Random(0)
    by_task = defaultdict(list)
    for l in open(a.tasks_file, encoding="utf-8"):
        r = json.loads(l); by_task[r["task"]].append(r)
    items = []
    for t in sorted(by_task):
        if a.only_tasks and t not in a.only_tasks:
            continue
        rs = by_task[t]
        items += sorted(rng.sample(rs, a.max_per_task), key=lambda r: r["idx"]) \
            if a.max_per_task and len(rs) > a.max_per_task else rs
    mc = {}
    if "mc" not in a.skip:
        for t in a.mc_tasks:
            try:
                mc[t] = load_task(t, a.mc_limit)
            except Exception as e:
                print(f"  SKIP mc {t}: {e}", flush=True)
    vals = {}
    if "val" not in a.skip:
        for spec in a.val_bins:
            name, path = spec.split("=", 1)
            vals[name] = PackedDataset(path, 1024)

    tok = AutoTokenizer.from_pretrained(todo[0])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop = FirstLineStop(tok, 0, 1)

    for snap in todo:
        t0 = time.time()
        pp = os.path.join(snap, "provenance.json")
        prov = json.load(open(pp)) if os.path.exists(pp) else dict(step=-1, tokens=0)
        model = AutoModelForCausalLM.from_pretrained(
            snap, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
        model.generation_config.use_cache = True
        print(f"== {snap} (step {prov['step']}, {prov['tokens'] / 1e6:.0f}M tokens)", flush=True)
        res = dict(snapshot=snap, **prov)
        all_items = []
        if "elemental" not in a.skip:
            res["elemental"], it = eval_elemental(model, tok, items, device,
                                                  a.elemental_formats, a.batch_size, stop)
            all_items += [dict(block="elemental", **x) for x in it]
        if mc:
            res["mc"] = {}
            for t, ex in mc.items():
                for fmt in a.mc_formats:
                    if t in ("winogrande", "lambada") and fmt == "instruction":
                        continue
                    r, it = eval_mc(model, tok, t, ex, device, fmt, a.batch_size // 2)
                    res["mc"][f"{t}/{fmt}"] = r
                    all_items += [dict(block="mc", task=t, fmt=fmt, **x) for x in it]
            print("    mc " + " ".join(f"{k}={v['acc_norm']:.3f}" for k, v in res["mc"].items()
                                       if k.endswith("/raw")), flush=True)
        if vals:
            res["val"] = {n: stream_ce(model, ds, 1024, device, 8, a.val_batches)
                          for n, ds in vals.items()}
            print("    val " + " ".join(f"{n}={v['ce']:.3f}" for n, v in res["val"].items()), flush=True)
        res["eval_seconds"] = round(time.time() - t0, 1)
        stem = os.path.join(a.out_dir, os.path.basename(snap))
        with gzip.open(stem + ".items.jsonl.gz.tmp", "wt", encoding="utf-8") as f:
            for x in all_items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        os.replace(stem + ".items.jsonl.gz.tmp", stem + ".items.jsonl.gz")
        json.dump(res, open(stem + ".json.tmp", "w"), indent=1)
        os.replace(stem + ".json.tmp", stem + ".json")   # the .json marks the snapshot done
        print(f"    done in {res['eval_seconds']:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
