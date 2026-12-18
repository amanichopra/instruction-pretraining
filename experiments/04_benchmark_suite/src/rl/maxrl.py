"""Post-training by weighted maximum likelihood (arXiv:2610.40564, "one algorithm").

Every mode minimizes  -(1/T) sum_i w_i sum_t log pi(y_it | x_i, y_i<t)  over response tokens,
with T = response tokens in the batch (token mean), AdamW(0.9, 0.999), wd 0.01, clip 1.0,
constant LR, no KL, no ratio clipping. Modes differ only in the data and the weights:

  maxrl      sample N completions per prompt at T=1; correct ones get w = 1/p_hat
             (p_hat = pass rate in the group), wrong ones w = 0.       (the paper's MaxRL)
  reinforce  same samples, w = r - p_hat (group-mean baseline, negatives kept).
  sft        no sampling: the gold answer " X" + EOS, w = 1.   (supervised baseline, same prompts)

Task: generative multiple choice on the TRAIN splits of 8 tasks (src/evaluation/suite.py
RL_TRAIN_TASKS); reward 1 iff the first letter written is the gold one. Prompts carry 0-3
random train shots, so models that never write a bare letter zero-shot still get signal.
The last 150 train items of each task are held out for monitoring; test splits are never used.

Deviation from the paper: generation is synchronous and on-policy (one GPU), not an async buffer.
"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.evaluation.suite import (RL_TRAIN_TASKS, ctx_gen, fit, gen_gold, load, parse_letter, MAX_CTX)

HOLDOUT = 150


def power_guard(max_w):
    import subprocess
    lim = float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"]).split()[0])
    if lim > max_w + 0.5:
        sys.exit(f"GPU power limit is {lim:.0f} W (> {max_w} W). Run: sudo nvidia-smi -pl {max_w}")
    print(f"GPU power limit {lim:.0f} W", flush=True)


def build_pool():
    train, hold = {}, {}
    for t in RL_TRAIN_TASKS:
        ex = load(t, "train")
        random.Random(0).shuffle(ex)
        for e in ex:
            e["_task"] = t
        hold[t], train[t] = ex[:HOLDOUT], ex[HOLDOUT:]
    return train, hold


def make_prompt(tok, e, pool, fmt, rng, max_shots):
    k = rng.randint(0, max_shots)
    shots = [ctx_gen(s, fmt) + " " + gen_gold(s) for s in rng.sample(pool, k)] if k else []
    return fit(tok, shots, ctx_gen(e, fmt), budget=MAX_CTX - 8)


def n_opts(e):
    return 2 if e["kind"] == "yn" else len(e["choices"])


@torch.no_grad()
def sample(model, tok, prompts, n, max_new, temp, greedy=False):
    """-> list over prompts of list of response token-id lists (cut after first newline/EOS)."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    g = model.generate(**enc, max_new_tokens=max_new, do_sample=not greedy, temperature=None if greedy else temp,
                       top_p=None if greedy else 1.0, top_k=None if greedy else 0,
                       num_return_sequences=1 if greedy else n, use_cache=True,
                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    L = enc["input_ids"].shape[1]
    outs = []
    for row in g[:, L:].tolist():
        cut = []
        for t in row:
            cut.append(t)
            if t == tok.eos_token_id or "\n" in tok.decode([t]):
                break
        outs.append(cut)
    k = 1 if greedy else n
    return [outs[i * k:(i + 1) * k] for i in range(len(prompts))]


def evaluate(model, tok, hold, fmt, shots_list=(0, 3)):
    model.eval()
    res = {}
    for k in shots_list:
        tot = hit = valid = 0
        for t, ex in hold.items():
            rng = random.Random(7)
            prompts = [make_prompt(tok, e, ex, fmt, rng, 0) if k == 0 else
                       fit(tok, [ctx_gen(s, fmt) + " " + gen_gold(s) for s in rng.sample(ex, k)], ctx_gen(e, fmt),
                           budget=MAX_CTX - 8) for e in ex]
            for i in range(0, len(prompts), 64):
                outs = sample(model, tok, prompts[i:i + 64], 1, 4, 1.0, greedy=True)
                for e, o in zip(ex[i:i + 64], outs):
                    L = parse_letter(tok.decode(o[0], skip_special_tokens=True), n_opts(e))
                    valid += L is not None; hit += L == gen_gold(e); tot += 1
        res[f"{k}shot"] = hit / tot
        res[f"{k}shot_valid"] = valid / tot
    model.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="HF dir")
    p.add_argument("--out", required=True, help="run dir; writes hf/ and log.jsonl")
    p.add_argument("--fmt", default="instruction", choices=["plain", "instruction", "chatml"])
    p.add_argument("--mode", default="maxrl", choices=["maxrl", "reinforce", "sft"])
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--prompts", type=int, default=32)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-shots", type=int, default=3)
    p.add_argument("--micro", type=int, default=64)
    p.add_argument("--holdout-n", type=int, default=150, help="items per task scored at each eval")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-watts", type=int, default=150)
    p.add_argument("--device", default="cuda", help="cpu only for smoke tests")
    a = p.parse_args()
    if a.device == "cuda":
        power_guard(a.max_watts)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.init)
    tok.padding_side = "left"; tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16 if a.device == "cuda" else torch.float32).to(a.device)
    model.generation_config.use_cache = True
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.01)
    train, hold = build_pool()
    tasks = list(train)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    def log(d):
        logf.write(json.dumps(d) + "\n"); logf.flush()

    hold = {t: ex[:a.holdout_n] for t, ex in hold.items()}
    r0 = evaluate(model, tok, hold, a.fmt)
    log(dict(update=0, **{f"hold_{k}": v for k, v in r0.items()}))
    print("update 0 holdout", r0, flush=True)
    t0 = time.time()
    for u in range(1, a.updates + 1):
        batch = [rng.choice(train[rng.choice(tasks)]) for _ in range(a.prompts)]
        # shots are drawn from the item's own task
        prompts = [make_prompt(tok, e, train[e["_task"]], a.fmt, rng, a.max_shots) for e in batch]
        seqs = []  # (prompt_ids, resp_ids, weight)
        rewards = []
        if a.mode == "sft":
            for pr, e in zip(prompts, batch):
                resp = tok(" " + gen_gold(e), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                seqs.append((pr, resp, 1.0))
        else:
            model.eval()
            groups = sample(model, tok, prompts, a.n, 6, 1.0)
            model.train()
            for pr, e, grp in zip(prompts, batch, groups):
                r = [float(parse_letter(tok.decode(o, skip_special_tokens=True), n_opts(e)) == gen_gold(e)) for o in grp]
                ph = sum(r) / len(r)
                rewards.append(ph)
                for o, ri in zip(grp, r):
                    w = (ri / ph if ph > 0 else 0.0) if a.mode == "maxrl" else ri - ph
                    if w != 0.0:
                        seqs.append((pr, o, w))
        if not seqs:
            log(dict(update=u, reward=sum(rewards) / len(rewards), n_seqs=0)); continue
        T = sum(len(s[1]) for s in seqs)
        if a.mode != "sft":
            T = sum(len(o) for grp in groups for o in grp)   # all non-prompt tokens in the batch
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for i in range(0, len(seqs), a.micro):
            mb = seqs[i:i + a.micro]
            ids = [tok(pr, add_special_tokens=False)["input_ids"][-(MAX_CTX - len(o)):] + o for pr, o, _ in mb]
            L = max(map(len, ids))
            x = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
            wt = torch.zeros((len(mb), L))
            for j, (s, (_, o, w)) in enumerate(zip(ids, mb)):
                x[j, L - len(s):] = torch.tensor(s)          # left pad
                wt[j, L - len(o):] = w                        # weight on response tokens
            att = (torch.arange(L)[None] >= (L - torch.tensor([len(s) for s in ids]))[:, None]).long()
            x, wt, att = x.to(a.device), wt.to(a.device), att.to(a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()
            lp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(mb), -1)
            loss = -(lp * wt[:, 1:]).sum() / T
            loss.backward()
            tot_loss += loss.item()
            del logits, lp
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        if u % 10 == 0:
            rec = dict(update=u, loss=tot_loss, grad_norm=gn, n_seqs=len(seqs), tokens=T,
                       sec=round(time.time() - t0, 1))
            if rewards:
                rec["reward"] = sum(rewards) / len(rewards)
                rec["frac_solved_any"] = sum(r > 0 for r in rewards) / len(rewards)
            log(rec)
            print(rec, flush=True)
        if u % a.eval_every == 0 or u == a.updates:
            r = evaluate(model, tok, hold, a.fmt)
            log(dict(update=u, **{f"hold_{k}": v for k, v in r.items()}))
            print(f"update {u} holdout", r, flush=True)
    model.save_pretrained(os.path.join(a.out, "hf"))
    tok.save_pretrained(os.path.join(a.out, "hf"))
    print("saved", os.path.join(a.out, "hf"), flush=True)


if __name__ == "__main__":
    main()
