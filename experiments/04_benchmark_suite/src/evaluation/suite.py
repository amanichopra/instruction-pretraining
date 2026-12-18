"""Experiment 04 benchmark suite: free, exact-scored, full eval splits.

Three families, each run in two prompt formats ("plain" and "instruction" =
the FineInstructions "Instruction: ...\\n\\nAnswer:" template, arm B's training format):

  ll   log-likelihood multiple choice, lm-evaluation-harness-style prompts. The
       Instruction Pre-Training paper's protocol (arXiv:2406.14491): 0-shot WinoGrande,
       PIQA, HellaSwag; 5-shot ARC-e, ARC-c, BoolQ, SIQA, OBQA, MMLU. We add SciQ,
       CommonsenseQA and 0-shot of everything. Metric acc_norm (log p / answer bytes),
       MMLU acc on the letter.
  gen  generative multiple choice: options listed with letters, the model must WRITE
       the letter (greedy, 4 tokens). This is what RL optimizes (src/rl/maxrl.py), on the
       train splits; eval uses the test/validation splits only.
  gsm8k 5-shot chain-of-thought, greedy, exact match of the final number.

Few-shot examples come from each task's train split (fixed seed). Prompts are cut
to the models' 1,024-token training context by dropping shots, then left-truncating.

  python src/evaluation/suite.py --model runs/arm_a_pretrain/hf --label A \
      --out results/exp04/A.json
"""
import argparse, json, os, random, re, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.evaluation.benchmarks import score_continuations

MAX_CTX = 1024
LETTERS = "ABCDE"
FMT = {
    "plain": lambda body: body + "\nAnswer:",
    "instruction": lambda body: "Instruction: " + body + "\n\nAnswer:",
    "chatml": lambda body: "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n",
}


# ---------------------------------------------------------------- task data
def _hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def load(name, split):
    """-> list of dict(q, choices, gold, passage?, kind) ; kind in mc|wino|yn"""
    from datasets import load_dataset
    out = []
    if name in ("arc_easy", "arc_challenge"):
        sp = {"eval": "test", "train": "train"}[split]
        d = load_dataset("allenai/ai2_arc", "ARC-Easy" if name == "arc_easy" else "ARC-Challenge", split=sp)
        for r in d:
            lb = r["choices"]["label"]
            if r["answerKey"] in lb:
                out.append(dict(q=r["question"].strip(), choices=[c.strip() for c in r["choices"]["text"]],
                                gold=lb.index(r["answerKey"])))
    elif name == "openbookqa":
        d = load_dataset("allenai/openbookqa", "main", split={"eval": "test", "train": "train"}[split])
        for r in d:
            out.append(dict(q=r["question_stem"].strip(), choices=[c.strip() for c in r["choices"]["text"]],
                            gold=r["choices"]["label"].index(r["answerKey"])))
    elif name == "sciq":
        d = load_dataset("allenai/sciq", split={"eval": "test", "train": "train"}[split])
        rng = random.Random(0)
        for r in d:
            ch = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
            perm = list(range(4)); rng.shuffle(perm)   # the dataset puts gold last
            out.append(dict(q=r["question"].strip(), passage=r["support"].strip(),
                            choices=[ch[i].strip() for i in perm], gold=perm.index(3)))
    elif name == "boolq":
        d = load_dataset("google/boolq", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            out.append(dict(q=r["question"].strip() + "?", passage=r["passage"].strip(),
                            choices=["no", "yes"], gold=int(r["answer"]), kind="yn"))
    elif name == "piqa":
        d = load_dataset("baber/piqa", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            out.append(dict(q=r["goal"].strip(), choices=[r["sol1"].strip(), r["sol2"].strip()], gold=int(r["label"])))
    elif name == "siqa":
        d = load_dataset("baber/social_i_qa", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            out.append(dict(q=f"{r['context'].strip()} {r['question'].strip()}",
                            choices=[r["answerA"], r["answerB"], r["answerC"]], gold=int(r["label"]) - 1))
    elif name == "csqa":
        d = load_dataset("tau/commonsense_qa", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            out.append(dict(q=r["question"].strip(), choices=list(r["choices"]["text"]),
                            gold=r["choices"]["label"].index(r["answerKey"])))
    elif name == "hellaswag":
        d = load_dataset("Rowan/hellaswag", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            out.append(dict(q=_hs_pre(r["activity_label"] + ": " + ctx),
                            choices=[_hs_pre(e) for e in r["endings"]], gold=int(r["label"]), kind="hs"))
    elif name == "winogrande":
        d = load_dataset("allenai/winogrande", "winogrande_xl", split={"eval": "validation", "train": "train"}[split])
        for r in d:
            i = r["sentence"].index("_")
            out.append(dict(q=r["sentence"], pre=r["sentence"][:i], post=r["sentence"][i + 1:].strip(),
                            choices=[r["option1"], r["option2"]], gold=int(r["answer"]) - 1, kind="wino"))
    elif name == "mmlu":
        d = load_dataset("cais/mmlu", "all", split={"eval": "test", "train": "dev"}[split])
        for r in d:
            out.append(dict(q=r["question"].strip(), choices=list(r["choices"]), gold=int(r["answer"]),
                            subject=r["subject"], kind="mmlu"))
    else:
        raise ValueError(name)
    for e in out:
        e.setdefault("kind", "mc")
    return out


# ---------------------------------------------------------------- prompt rendering
def body_ll(e):
    """question text for log-likelihood scoring (harness style), choices scored as ' {c}'."""
    if e["kind"] == "mmlu":
        subj = e["subject"].replace("_", " ")
        opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
        return f"The following is a multiple choice question about {subj}.\n\n{e['q']}\n{opts}"
    if e["kind"] == "yn":
        return f"{e['passage']}\nQuestion: {e['q']}"
    if e.get("passage"):
        return f"{e['passage']}\nQuestion: {e['q']}"
    if e["kind"] == "hs":
        return e["q"]
    return f"Question: {e['q']}"


def ll_choices(e):
    if e["kind"] == "mmlu":
        return [" " + LETTERS[i] for i in range(len(e["choices"]))]
    return [" " + c for c in e["choices"]]


def ctx_ll(e, fmt):
    if e["kind"] == "hs" and fmt == "plain":
        return e["q"]                       # pure continuation, no "Answer:"
    return FMT[fmt](body_ll(e))


def body_gen(e):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(e["choices"]))
    head = f"{e['passage']}\n\n" if e.get("passage") else ""
    if e["kind"] == "yn":
        opts = "A. yes\nB. no"
    return (f"{head}Question: {e['q']}\n{opts}\n"
            f"Answer with the letter of the correct option.")


def gen_gold(e):
    if e["kind"] == "yn":
        return "A" if e["gold"] == 1 else "B"
    return LETTERS[e["gold"]]


def ctx_gen(e, fmt):
    return FMT[fmt](body_gen(e))


def fit(tok, shots, query, sep="\n\n", budget=MAX_CTX - 16):
    """drop shots from the front until the prompt fits `budget` tokens."""
    while True:
        s = sep.join(shots + [query])
        if len(tok(s, add_special_tokens=False)["input_ids"]) <= budget or not shots:
            return s
        shots = shots[1:]


# ---------------------------------------------------------------- scorers
def run_ll(model, tok, task, ex, shots_pool, k, fmt, bs, device):
    rng = random.Random(1234)
    pairs, spans = [], []
    for e in ex:
        shots = []
        if k:
            for s in rng.sample(shots_pool, k):
                if s["kind"] == "wino":
                    shots.append(s["pre"] + s["choices"][s["gold"]] + " " + s["post"])
                else:
                    shots.append(ctx_ll(s, fmt) + ll_choices(s)[s["gold"]])
        if e["kind"] == "wino":   # partial scoring: score the shared suffix
            for c in e["choices"]:
                ctx = fit(tok, shots, (e["pre"] + c).rstrip())
                pairs.append((ctx, " " + e["post"]))
            spans.append(2)
            continue
        ctx = fit(tok, shots, ctx_ll(e, fmt))
        for c in ll_choices(e):
            pairs.append((ctx, c))
        spans.append(len(e["choices"]))
    sc = score_continuations(model, tok, pairs, device, bs, max_len=MAX_CTX)
    off, hit, hitn, per = 0, 0, 0, []
    for e, n in zip(ex, spans):
        sub = sc[off:off + n]; off += n
        conts = [p[1] for p in pairs[off - n:off]]
        lp = [s[0] for s in sub]
        lpn = [s[0] / max(len(c.encode()), 1) for s, c in zip(sub, conts)]
        a = int(max(range(n), key=lambda i: lp[i]) == e["gold"])
        an = int(max(range(n), key=lambda i: lpn[i]) == e["gold"])
        hit += a; hitn += an; per.append(a if e["kind"] in ("mmlu", "wino") else an)
    N = len(ex)
    metric = "acc" if ex[0]["kind"] in ("mmlu", "wino") else "acc_norm"
    return dict(acc=hit / N, acc_norm=hitn / N, score=sum(per) / N, metric=metric, n=N, per_item=per)


@torch.no_grad()
def generate(model, tok, prompts, max_new, bs, device, stop_nl=True):
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_CTX - max_new, add_special_tokens=False).to(device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                           pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def parse_letter(s, n):
    m = re.match(r"\s*\(?([A-E])\b", s)
    if m and LETTERS.index(m.group(1)) < n:
        return m.group(1)
    return None


def run_gen(model, tok, task, ex, shots_pool, k, fmt, bs, device):
    rng = random.Random(1234)
    prompts = []
    for e in ex:
        shots = [ctx_gen(s, fmt) + " " + gen_gold(s) for s in (rng.sample(shots_pool, k) if k else [])]
        prompts.append(fit(tok, shots, ctx_gen(e, fmt), budget=MAX_CTX - 8))
    outs = generate(model, tok, prompts, 4, bs, device)
    per, valid, picks = [], 0, {}
    for e, o in zip(ex, outs):
        n = 2 if e["kind"] == "yn" else len(e["choices"])
        L = parse_letter(o, n)
        valid += L is not None
        picks[L] = picks.get(L, 0) + 1
        per.append(int(L == gen_gold(e)))
    N = len(ex)
    return dict(score=sum(per) / N, metric="exact_letter", n=N, valid_rate=valid / N,
                pick_dist={str(k_): v / N for k_, v in sorted(picks.items(), key=lambda x: str(x[0]))},
                per_item=per, sample_outputs=outs[:5])


def gsm_ans(s):
    m = re.search(r"####\s*(-?[\d,\.]+)", s)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def run_gsm8k(model, tok, fmt, bs, device, limit=None):
    from datasets import load_dataset
    tr = load_dataset("openai/gsm8k", "main", split="train")
    te = load_dataset("openai/gsm8k", "main", split="test")
    te = list(te)[:limit] if limit else list(te)
    rng = random.Random(1234)
    shots = [FMT[fmt]("Question: " + r["question"]) + " " + r["answer"] for r in rng.sample(list(tr), 5)]
    prompts = [fit(tok, shots, FMT[fmt]("Question: " + r["question"]), budget=MAX_CTX - 260) for r in te]
    outs = generate(model, tok, prompts, 256, bs, device)
    per = []
    for r, o in zip(te, outs):
        o = re.split(r"\n\n|Question:|Instruction:", o)[0]
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        p = gsm_ans(o)
        per.append(int(p is not None and p.lstrip("0") == gold.lstrip("0")))
    return dict(score=sum(per) / len(te), metric="exact_match", n=len(te), per_item=per, sample_outputs=outs[:3])


def run_blimp(model, tok, bs, device):
    """BLiMP (67 grammatical minimal-pair paradigms x 1000): correct iff log p(good) > log p(bad),
    whole sentence scored after EOS. Format-free, so no prompt template."""
    from datasets import get_dataset_config_names, load_dataset
    per, by_field = [], {}
    for cfg in get_dataset_config_names("nyu-mll/blimp"):
        d = load_dataset("nyu-mll/blimp", cfg, split="train")
        pairs = []
        for r in d:
            pairs += [("", r["sentence_good"]), ("", r["sentence_bad"])]
        sc = score_continuations(model, tok, pairs, device, bs * 4, max_len=MAX_CTX)
        hits = [int(sc[2 * i][0] > sc[2 * i + 1][0]) for i in range(len(d))]
        per += hits
        f = d[0]["field"]
        by_field.setdefault(f, []).extend(hits)
    return dict(score=sum(per) / len(per), metric="acc", n=len(per), per_item=per,
                by_field={k: sum(v) / len(v) for k, v in by_field.items()})


# ---------------------------------------------------------------- plan
LL_PLAN = [  # (task, shots)  -- Instruction-PT protocol + extras
    ("winogrande", 0), ("piqa", 0), ("hellaswag", 0),
    ("arc_easy", 5), ("arc_challenge", 5), ("boolq", 5), ("siqa", 5), ("openbookqa", 5), ("mmlu", 5),
    ("sciq", 0), ("csqa", 0),
    ("arc_easy", 0), ("arc_challenge", 0), ("boolq", 0), ("siqa", 0), ("openbookqa", 0),
]
GEN_TASKS = ["arc_easy", "arc_challenge", "openbookqa", "sciq", "boolq", "piqa", "siqa", "csqa", "mmlu"]
RL_TRAIN_TASKS = ["arc_easy", "arc_challenge", "openbookqa", "sciq", "boolq", "piqa", "siqa", "csqa"]
HELDOUT_FROM_RL = ["mmlu", "hellaswag", "winogrande", "gsm8k"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--formats", nargs="*", default=["plain", "instruction"])
    p.add_argument("--families", nargs="*", default=["ll", "gen", "blimp"])
    p.add_argument("--gen-shots", nargs="*", type=int, default=[0, 5])
    p.add_argument("--limit", type=int, default=None, help="debug: items per task")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"label": a.label, "model": a.model, "rows": {}}
    rows = res["rows"]
    cache = {}

    def data(t, split):
        if (t, split) not in cache:
            cache[(t, split)] = load(t, split)
        return cache[(t, split)]

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out + ".tmp", "w"))
        os.replace(a.out + ".tmp", a.out)

    jobs = []
    for fmt in a.formats:
        if "ll" in a.families:
            jobs += [("ll", t, k, fmt) for t, k in LL_PLAN]
        if "gen" in a.families:
            jobs += [("gen", t, k, fmt) for k in a.gen_shots for t in GEN_TASKS]
        if "gsm8k" in a.families:
            jobs.append(("gsm8k", "gsm8k", 5, fmt))
    if "blimp" in a.families:
        jobs.append(("blimp", "blimp", 0, "none"))
    for fam, t, k, fmt in jobs:
        key = f"{fam}/{t}/{k}shot/{fmt}"
        if key in rows:
            continue
        if fam == "ll" and t == "winogrande" and fmt != "plain":
            continue
        t0 = time.time()
        if fam == "blimp":
            r = run_blimp(model, tok, a.bs, device)
        elif fam == "gsm8k":
            r = run_gsm8k(model, tok, fmt, a.bs, device, a.limit)
        else:
            ex = data(t, "eval")[:a.limit] if a.limit else data(t, "eval")
            pool = data(t, "train")
            fn = run_ll if fam == "ll" else run_gen
            r = fn(model, tok, t, ex, pool, k, fmt, a.bs, device)
        r["seconds"] = round(time.time() - t0, 1)
        rows[key] = r
        save()
        extra = f" valid {r['valid_rate']*100:4.0f}%" if "valid_rate" in r else ""
        print(f"{a.label:14s} {key:38s} {r['score']*100:5.1f} ({r['metric']}, n={r['n']}, {r['seconds']}s){extra}",
              flush=True)
    print("done", a.out)


if __name__ == "__main__":
    main()
