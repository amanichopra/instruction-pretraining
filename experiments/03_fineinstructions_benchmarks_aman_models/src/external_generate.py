"""Greedy generation on the paper's external benchmarks: MixEval, MT-Bench-101, AlpacaEval.

The old free-form eval (generate.py) drew its prompts from held-out FineInstructions
pairs, i.e. arm B's own training distribution. These benchmarks are external to every
arm, which is what the paper reports (Table 1).

Protocol, following the paper (arXiv:2601.22146, Sec. 4):
  * every benchmark prompt is wrapped in the training template
    "Instruction: {prompt}\\n\\nAnswer: " -- the paper uses this same template for the
    raw-pretrained baseline, so all arms see identical prompts
  * greedy decoding
  * MixEval: official prompt construction (MixEval repo, version 2024-08-11), Standard + Hard
  * MT-Bench-101 "single-turn": each judged turn is one prompt whose instruction holds the
    gold earlier turns followed by the current user message; the model answers once
  * AlpacaEval: the 805 AlpacaEval instructions, as-is

Generation stops at EOS or <|im_end|>; anything from a self-started new turn on is cut.
Experiment 03 copy: adds the ChatML template (Aman's sft_low training format, used for both
arms as the paper does) and a 2048-token context.
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import external_prompts as P

# Prompt templates. The paper wraps every benchmark prompt in the instruction arm's training
# template and uses that same template for the raw baseline. Aman's sft_low arm was trained on
# ChatML, so "chatml" is the protocol for his models; "instruction" is experiment 01's template.
TEMPLATES = {
    "chatml": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
    "instruction": ("Instruction: ", "\n\nAnswer: "),
}
STOP_MARKERS = ["<|im_end|>", "<|im_start|>", "<|endoftext|>", "\nInstruction:"]

BENCH_DIR = os.environ.get("BENCH_DIR", "data/benchmarks")
BENCHMARKS = ["mixeval", "mtbench101", "alpacaeval"]
MIXEVAL_VERSION = "2024-08-11"


def load_mixeval(root=BENCH_DIR):
    items = []
    for split in ["mixeval", "mixeval-hard"]:
        for ptype in ["free-form", "multiple-choice"]:
            d = json.load(open(f"{root}/mixeval-{MIXEVAL_VERSION}/{split}/{ptype}.json"))
            for k, e in d.items():
                prompt = (P.construct_prompt_freeform(e) if ptype == "free-form"
                          else P.construct_prompt_multichoice(e))
                items.append(dict(id=f"{split}/{ptype}/{k}", split=split, problem_type=ptype,
                                  benchmark_name=e["benchmark_name"], prompt=e["prompt"],
                                  context=e.get("context"), options=e.get("options"),
                                  target=e["target"], instruction=prompt))
    return items


def load_mtbench101(root=BENCH_DIR):
    items = []
    for line in open(f"{root}/mtbench101/mtbench101.jsonl"):
        d = json.loads(line)
        hist = d["history"]
        for t, turn in enumerate(hist):
            if d["task"] in P.skip_first_tasks and t == 0:
                continue  # official: the first turn of these tasks is context, never judged
            prev = hist[:t]
            flat = "".join(f"User: {h['user']}\nAssistant: {h['bot']}\n\n" for h in prev)
            instruction = (flat + f"User: {turn['user']}") if prev else turn["user"]
            items.append(dict(id=f"{d['task']}/{d['id']}/{t + 1}", task=d["task"],
                              multi_id=d["id"], turn_id=t + 1, history=prev,
                              user=turn["user"], gold_bot=turn["bot"],
                              instruction=instruction))
    return items


def load_alpacaeval(root=BENCH_DIR):
    d = json.load(open(f"{root}/alpaca_eval/alpaca_eval.json"))
    return [dict(id=str(i), instruction=e["instruction"], dataset=e["dataset"])
            for i, e in enumerate(d)]


LOADERS = dict(mixeval=load_mixeval, mtbench101=load_mtbench101, alpacaeval=load_alpacaeval)


def cut_answer(text):
    """Keep only the answer: drop everything from the first end-of-turn / new-turn marker on."""
    cut = min([i for i in (text.find(m) for m in STOP_MARKERS) if i >= 0], default=len(text))
    return text[:cut].strip()


@torch.no_grad()
def generate_sorted(model, tok, prompts, device, max_new_tokens=512, min_new_tokens=128,
                    batch_size=64, context_len=2048):
    """Greedy, length-sorted batches: each batch gets min(cap, context - longest prompt) new
    tokens, so short prompts aren't truncated to make room for a fixed budget. Prompts longer
    than context - min_new_tokens are left-truncated (the 'Answer:' cue survives)."""
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    max_prompt = context_len - min_new_tokens
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    truncated = [len(x) > max_prompt for x in ids]
    ids = [x[-max_prompt:] for x in ids]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    outs = [None] * len(ids)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        longest = max(len(ids[i]) for i in idx)
        budget = min(max_new_tokens, context_len - longest)
        enc = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt").to(device)
        # weights are already bf16; autocast here only adds overhead (~5x slower per step)
        # use_cache: the exported generation_config.json sets it False (a training-time
        # default), which makes every decoding step recompute the whole sequence
        stops = [tok.eos_token_id] + [t for t in [tok.convert_tokens_to_ids("<|im_end|>")]
                                      if t is not None and t != tok.unk_token_id]
        g = model.generate(**enc, max_new_tokens=budget, do_sample=False, use_cache=True,
                           pad_token_id=tok.eos_token_id, eos_token_id=stops)
        for j, i in enumerate(idx):
            new = g[j, enc["input_ids"].shape[1]:]
            hit = torch.isin(new, torch.tensor(stops, device=new.device)).nonzero()
            n_new = int(hit[0, 0].item()) + 1 if len(hit) else int(new.shape[0])
            raw = tok.decode(new[:n_new], skip_special_tokens=False)
            outs[i] = dict(text=cut_answer(raw), raw=raw, terminated=bool(len(hit)),
                           n_new_tokens=n_new, budget=budget, prompt_truncated=truncated[i])
        if (b // batch_size) % 20 == 0:
            print(f"   {b + len(idx)}/{len(ids)}", flush=True)
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="label=path pairs")
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    p.add_argument("--max-new-tokens", type=int, default=512,
                   help="MixEval's official close-ended cap; the 1024-token context bounds the rest")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="first N items per benchmark (smoke test)")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--template", default="chatml", choices=list(TEMPLATES))
    p.add_argument("--context-len", type=int, default=2048, help="Aman's models train at 2048")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(a.out_dir, exist_ok=True)
    for bench in a.benchmarks:
        items = LOADERS[bench]()[:a.limit]
        pre, mid = TEMPLATES[a.template]
        prompts = [pre + it["instruction"] + mid for it in items]
        out = f"{a.out_dir}/generations_{bench}.json"
        res = json.load(open(out)) if os.path.exists(out) else {}
        if res.get("n_items") != len(items):
            res = {"benchmark": bench, "n_items": len(items), "template": a.template,
                   "items": items, "models": {}}
        for ms in a.models:
            label, path = ms.split("=", 1)
            if label in res["models"]:
                print(f"[{bench}] {label}: already generated, skipping", flush=True)
                continue
            print(f"[{bench}] {label}: {len(items)} prompts", flush=True)
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
            t0 = time.time()
            gens = generate_sorted(model, tok, prompts, "cuda", a.max_new_tokens,
                                   batch_size=a.batch_size, context_len=a.context_len)
            n = len(gens)
            agg = dict(terminated_frac=sum(g["terminated"] for g in gens) / n,
                       mean_new_tokens=sum(g["n_new_tokens"] for g in gens) / n,
                       cut_frac=sum(g["text"] != g["raw"].strip() for g in gens) / n,
                       empty_frac=sum(not g["text"] for g in gens) / n,
                       prompt_truncated_frac=sum(g["prompt_truncated"] for g in gens) / n,
                       seconds=round(time.time() - t0, 1))
            res["models"][label] = dict(path=path, aggregate=agg, generations=gens)
            print(f"   {json.dumps(agg)}", flush=True)
            json.dump(res, open(out, "w"), indent=1)  # save after every model: resumable
            del model
            torch.cuda.empty_cache()
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
