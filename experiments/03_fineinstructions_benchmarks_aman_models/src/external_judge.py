"""Judge MixEval and MT-Bench-101 generations the way the paper does (GPT-5 mini).

  mixeval    : official MixEval close-ended parsers. Free-form answers get a 0-1
               correctness score against the gold answer(s); multiple-choice answers have
               the chosen option letter extracted, then compared with the target. Score =
               sample-weighted mean of the two, per split (Standard / Hard), x100.
  mtbench101 : official per-task rubrics (OpenCompass), 1-10 per judged turn. A dialogue
               scores its worst turn; a task is the mean over its dialogues; the overall
               score is the mean over the 13 tasks.

Requests go through the OpenAI Batch API (half price). Every answer is cached in
results/external/judge_cache_<bench>.jsonl, so a rerun only pays for what is missing.
Responses whose verdict can't be parsed are resubmitted; whatever still fails afterwards is
handled as the official code does (MixEval: random option / random score, counted and
reported; MT-Bench-101: dropped).
"""
import argparse, json, os, random, re, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import external_prompts as P

JUDGE = "gpt-5-mini-2025-08-07"
# USD per 1M tokens, Batch API (half of standard). Used only for the printed estimate.
PRICE = {"gpt-5-mini-2025-08-07": (0.125, 1.0), "gpt-5.4-mini-2026-03-17": (0.375, 2.25)}  # batch prices; estimate only


def openai_client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key and os.path.exists(".env"):
        for line in open(".env"):
            if line.startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        sys.exit("OPENAI_API_KEY not set (put it in .env)")
    return OpenAI(api_key=key)


# ---------------------------------------------------------------- request builders

def mixeval_messages(it, response):
    if it["problem_type"] == "free-form":
        gold = "; ".join(f"<answer {i + 1}> {a}" for i, a in enumerate(it["target"]))
        return P.gpt_judge_for_closeended_freeform(it["prompt"], gold, response)
    opts = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(it["options"]))
    return P.gpt_judge_for_closeended_multiplechoice(it["prompt"], opts, response)


def mtbench_messages(it, response):
    history = "".join(f"\n\n Human: {h['user']}\n\nAssistant: {h['bot']}" for h in it["history"])
    history += f"\n\n Human: {it['user']}\n\nAssistant: "
    ref = []  # OpenCompass passes the gold dialogue up to and including this turn
    for h in it["history"] + [dict(user=it["user"], bot=it["gold_bot"])]:
        ref += [dict(role="user", content=h["user"]), dict(role="assistant", content=h["bot"])]
    system, template = P.eval_prompt_construct(it["task"], ref, history)
    return [{"role": "system", "content": system},
            {"role": "user", "content": template.replace("{prediction}", response)}]


BUILDERS = dict(mixeval=mixeval_messages, mtbench101=mtbench_messages)


# ---------------------------------------------------------------- verdict parsers (official)

def mixeval_score(judge_response):
    m = re.search(r"\[\[(\d+\.?\d*)\]\]", judge_response) or re.search(r"\[(\d+\.?\d*)\]", judge_response)
    if m:
        s = float(m.group(1))
        return s if 0 <= s <= 1 else None
    return None


def mixeval_option(judge_response):
    m = re.search(r"\[\[([A-Z])\]\]", judge_response) or re.search(r"\[([A-Z])\]", judge_response)
    return m.group(1) if m else None


def mtbench_score(judge_response):
    # The official parser takes the first "[n]" anywhere, which grabs bracketed years the judge
    # quotes ("Dr. No [1962]") before its verdict. Prefer the requested "Rating: [[n]]" format,
    # fall back to the official pattern, and accept only the rubric's 1-10 range.
    for pat in (r"Rating:\s*\[\[([0-9]+)\]\]", r"\[\[([0-9]+)\]\]", r"\[([0-9]+)\]"):
        hits = [int(x) for x in re.findall(pat, judge_response) if 1 <= int(x) <= 10]
        if hits:
            return hits[-1]
    return None


def parse(bench, it, text):
    if text is None:
        return None
    if bench == "mtbench101":
        return mtbench_score(text)
    if it["problem_type"] == "free-form":
        return mixeval_score(text)
    opt = mixeval_option(text)
    return opt if opt is not None and ord(opt) - ord("A") < len(it["options"]) else None


# ---------------------------------------------------------------- batch runner

def run_batches(client, reqs, cache_path, chunk=2000, max_in_flight=3, poll=30, reasoning_effort=None):
    """reqs: {custom_id: messages}. Returns {custom_id: (text, usage)} including cached ones."""
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            cache[r["custom_id"]] = (r["text"], r["usage"])
    todo = [cid for cid in reqs if cid not in cache]
    print(f"   {len(reqs)} requests, {len(reqs) - len(todo)} cached, {len(todo)} to submit", flush=True)
    queue = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    in_flight = {}  # batch_id -> list of custom_ids
    tmp_dir = os.path.dirname(cache_path)
    while queue or in_flight:
        while queue and len(in_flight) < max_in_flight:
            ids = queue.pop(0)
            path = f"{tmp_dir}/.batch_input_{os.getpid()}.jsonl"
            with open(path, "w") as f:
                for cid in ids:
                    body = {"model": JUDGE, "messages": reqs[cid]}
                    if reasoning_effort:
                        body["reasoning_effort"] = reasoning_effort
                    f.write(json.dumps({"custom_id": cid, "method": "POST",
                                        "url": "/v1/chat/completions", "body": body}) + "\n")
            fobj = client.files.create(file=open(path, "rb"), purpose="batch")
            b = client.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions",
                                      completion_window="24h")
            in_flight[b.id] = ids
            print(f"   submitted batch {b.id} ({len(ids)} requests)", flush=True)
        time.sleep(poll)
        for bid in list(in_flight):
            b = client.batches.retrieve(bid)
            if b.status in ("validating", "in_progress", "finalizing", "cancelling"):
                continue
            ids = in_flight.pop(bid)
            if b.status == "failed":
                errs = [e.code for e in (b.errors.data if b.errors else [])]
                print(f"   batch {bid} failed {errs}; requeueing", flush=True)
                if any(e in ("model_not_found", "invalid_api_key", "billing_hard_limit_reached") for e in errs):
                    sys.exit(f"non-retryable batch error {errs} (judge model {JUDGE}); stopping")
                if "token_limit_exceeded" in errs:
                    # enqueued-token limit: split smaller and wait for in-flight work to drain
                    half = max(1, len(ids) // 2)
                    queue[:0] = [ids[:half], ids[half:]] if len(ids) > 1 else [ids]
                    time.sleep(poll * 2)
                else:
                    queue.insert(0, ids)
                continue
            got = 0
            with open(cache_path, "a") as cf:
                for fid in [b.output_file_id, b.error_file_id]:
                    if not fid:
                        continue
                    for line in client.files.content(fid).text.splitlines():
                        r = json.loads(line)
                        resp = r.get("response") or {}
                        if resp.get("status_code") != 200:
                            continue  # left uncached -> picked up by the next rerun
                        body = resp["body"]
                        text = body["choices"][0]["message"]["content"]
                        usage = [body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]]
                        cache[r["custom_id"]] = (text, usage)
                        cf.write(json.dumps({"custom_id": r["custom_id"], "text": text,
                                             "usage": usage}) + "\n")
                        got += 1
            print(f"   batch {bid} {b.status}: {got}/{len(ids)} ok; "
                  f"{sum(cid in cache for cid in reqs)}/{len(reqs)} done overall", flush=True)
            missing = [cid for cid in ids if cid not in cache]
            if missing and b.status == "completed":
                queue.append(missing)
    return {cid: cache[cid] for cid in reqs if cid in cache}


# ---------------------------------------------------------------- metrics

def mixeval_metrics(items, verdicts):
    out = {}
    for split in ["mixeval", "mixeval-hard"]:
        per = defaultdict(list)
        for it, v in zip(items, verdicts):
            if it["split"] != split:
                continue
            if it["problem_type"] == "free-form":
                s = v
            else:
                s = 1.0 if v == chr(ord("A") + it["target"][0]) else 0.0
            per[it["problem_type"]].append(s)
            per["bench:" + it["benchmark_name"]].append(s)
        ff, mc = per["free-form"], per["multiple-choice"]
        pct = lambda xs: round(100 * sum(xs) / len(xs), 2) if xs else None
        out[split] = dict(overall=pct(ff + mc),  # official: sample-weighted over both halves
                          free_form=pct(ff), multiple_choice=pct(mc), n=len(ff) + len(mc),
                          per_benchmark={k[6:]: dict(score=round(100 * sum(v) / len(v), 1), n=len(v))
                                         for k, v in sorted(per.items()) if k.startswith("bench:")})
    return out


def mtbench_metrics(items, verdicts):
    by_dialogue = defaultdict(list)
    for it, v in zip(items, verdicts):
        if v is not None:
            by_dialogue[(it["task"], it["multi_id"])].append(v)
    by_task = defaultdict(list)
    for (task, _), scores in by_dialogue.items():
        by_task[task].append(min(scores))  # official: a dialogue scores its worst turn
    tasks = {t: round(sum(s) / len(s), 3) for t, s in sorted(by_task.items())}
    scored = [v for v in verdicts if v is not None]
    return dict(overall=round(sum(tasks.values()) / len(tasks), 3), per_task=tasks,
                turn_mean=round(sum(scored) / len(scored), 3),  # not official: no worst-turn min
                n_turns_scored=sum(v is not None for v in verdicts), n_turns=len(items),
                n_dialogues=len(by_dialogue))


# ---------------------------------------------------------------- main

def main():
    global JUDGE
    p = argparse.ArgumentParser()
    p.add_argument("--benchmarks", nargs="+", default=["mixeval", "mtbench101"],
                   choices=["mixeval", "mtbench101"])
    p.add_argument("--models", nargs="*", default=None, help="labels to judge (default: all)")
    p.add_argument("--judge-model", default=JUDGE)
    p.add_argument("--reasoning-effort", default=None,
                   help="unset = the API default, which is what the paper's runs would have used")
    p.add_argument("--retries", type=int, default=2, help="resubmissions for unparseable verdicts")
    p.add_argument("--limit", type=int, default=None, help="first N items (pilot / cost check)")
    p.add_argument("--dir", default="results")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    JUDGE = a.judge_model
    client = openai_client()
    rng = random.Random(a.seed)

    for bench in a.benchmarks:
        gen = json.load(open(f"{a.dir}/generations_{bench}.json"))
        items = gen["items"][:a.limit]
        labels = a.models or list(gen["models"])
        cache = f"{a.dir}/judge_cache_{bench}.jsonl"
        out_path = f"{a.dir}/{bench}{'' if a.limit is None else f'_pilot{a.limit}'}.json"
        report = json.load(open(out_path)) if os.path.exists(out_path) else {}
        report.update(judge_model=JUDGE, benchmark=bench, n_items=len(items))
        report.setdefault("models", {})
        for label in labels:
            gens = gen["models"][label]["generations"][:a.limit]
            print(f"[{bench}] {label}", flush=True)
            verdicts = [None] * len(items)
            tokens = [0, 0]
            for rnd in range(a.retries + 1):
                pending = [i for i, v in enumerate(verdicts) if v is None]
                if not pending:
                    break
                reqs = {f"{bench}|{label}|{i}|r{rnd}": BUILDERS[bench](items[i], gens[i]["text"])
                        for i in pending}
                res = run_batches(client, reqs, cache, reasoning_effort=a.reasoning_effort)
                for cid, (text, usage) in res.items():
                    i = int(cid.split("|")[2])
                    verdicts[i] = parse(bench, items[i], text)
                    tokens[0] += usage[0]; tokens[1] += usage[1]
            unparsed = [i for i, v in enumerate(verdicts) if v is None]
            if bench == "mixeval":  # official fallback for verdicts that never parse
                for i in unparsed:
                    it = items[i]
                    verdicts[i] = (round(rng.random(), 1) if it["problem_type"] == "free-form"
                                   else chr(ord("A") + rng.randrange(len(it["options"]))))
                m = mixeval_metrics(items, verdicts)
            else:
                m = mtbench_metrics(items, verdicts)
            pin, pout = PRICE.get(JUDGE, (0, 0))
            m.update(n_unparsed=len(unparsed), judge_tokens=dict(prompt=tokens[0], completion=tokens[1]),
                     est_cost_usd=round(tokens[0] / 1e6 * pin + tokens[1] / 1e6 * pout, 2))
            if bench == "mixeval":  # per-item 0-1 scores, for paired comparisons between arms
                scores = [v if it["problem_type"] == "free-form" else float(v == chr(ord("A") + it["target"][0]))
                          for it, v in zip(items, verdicts)]
            else:
                scores = verdicts
            report["models"][label] = dict(metrics=m, verdicts=verdicts, item_scores=scores)
            print(f"   {json.dumps({k: v for k, v in m.items() if k not in ('per_benchmark',)})}", flush=True)
            json.dump(report, open(out_path, "w"), indent=1)
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
