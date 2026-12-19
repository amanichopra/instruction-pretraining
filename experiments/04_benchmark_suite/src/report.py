"""Aggregate every result artifact into one markdown report."""
import argparse, glob, json, math, os, sys
from collections import defaultdict

ARM_ORDER = ["arm_a_pretrain", "arm_b_sft_from_scratch", "arm_c_pretrain_then_sft"]
ARM_DESC = {
    "arm_a_pretrain": "A - standard pretraining on raw documents",
    "arm_b_sft_from_scratch": "B - SFT-format pretraining from scratch (FineInstructions)",
    "arm_c_pretrain_then_sft": "C - pretrain then short SFT stage (classic pipeline)",
}


def read_metrics(run_dir):
    f = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(f):
        return [], []
    train, evals = [], []
    for line in open(f):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "eval" in r:
            evals.append(r)
        elif "loss" in r:
            train.append(r)
    return train, evals


def fmt_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


MTB_TASKS = ["CM", "SI", "AR", "TS", "CC", "CR", "FR", "SC", "SA", "MR", "GR", "IC", "PI"]
N_BOOT = 2000


def boot_ci(stat, units, seed=0):
    """Percentile 95% CI of stat(resampled units); units are resampled with replacement."""
    import random
    rng = random.Random(seed)
    vals = sorted(stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(N_BOOT))
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


def mtbench_paired(ext, d, x, y):
    """Official MT-Bench-101 score difference x - y, with a CI from resampling dialogues within tasks."""
    items = json.load(open(os.path.join(ext, "generations_mtbench101.json")))["items"]
    vx, vy = d["models"][x]["verdicts"], d["models"][y]["verdicts"]
    dia = defaultdict(lambda: [[], []])
    for it, a, b in zip(items, vx, vy):
        if a is not None and b is not None:
            dia[(it["task"], it["multi_id"])][0].append(a)
            dia[(it["task"], it["multi_id"])][1].append(b)
    by_task = defaultdict(list)  # per dialogue: (worst turn of x) - (worst turn of y)
    for (task, _), (a, b) in dia.items():
        by_task[task].append(min(a) - min(b))
    point = sum(sum(v) / len(v) for v in by_task.values()) / len(by_task)
    import random
    rng = random.Random(0)
    vals = []
    for _ in range(N_BOOT):  # stratified: each task's dialogues are resampled separately
        vals.append(sum(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for v in by_task.values())
                    / len(by_task))
    vals.sort()
    return point, vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


def write_external(W, ext):
    """Section 3: the paper's evaluation (MixEval, MT-Bench-101, AlpacaEval) on external prompts."""
    W("## 3. Paper protocol: external benchmarks\n")
    W("The paper's Table 1 evaluation, run on benchmarks none of the arms trained on. Every prompt "
      "is wrapped in the `Instruction: ...\\n\\nAnswer: ` template (the paper uses it for the "
      "raw-pretrained baseline too) and decoded greedily, up to 512 new tokens.\n")
    found = False

    f = os.path.join(ext, "mixeval.json")
    if os.path.exists(f):
        found = True
        d = json.load(open(f))
        W(f"### MixEval 2024-08-11 (judge/parser: {d['judge_model']}; accuracy %)\n")
        rows = []
        for arm in [x for x in ARM_ORDER if x in d["models"]]:
            m = d["models"][arm]["metrics"]
            s, h = m["mixeval"], m["mixeval-hard"]
            rows.append([arm, f"**{s['overall']:.1f}**", f"**{h['overall']:.1f}**",
                         f"{s['free_form']:.1f}", f"{s['multiple_choice']:.1f}",
                         f"{h['free_form']:.1f}", f"{h['multiple_choice']:.1f}", m["n_unparsed"]])
        W(fmt_table(["model", "Standard", "Hard", "Std free-form", "Std MC", "Hard free-form",
                     "Hard MC", "unparsed"], rows))
        n = d["models"][next(iter(d["models"]))]["metrics"]
        W(f"\nn = {n['mixeval']['n']} (Standard), {n['mixeval-hard']['n']} (Hard). Official MixEval "
          "scoring: free-form answers get a 0-1 correctness score against the gold answers, "
          "multiple-choice answers have the chosen option extracted, and the split score is the "
          "sample-weighted mean. `unparsed` verdicts get the official random fallback. For "
          "reference, chance on the multiple-choice half is roughly 25-35%.\n")
        B = "arm_b_sft_from_scratch"
        others = [o for o in ("arm_a_pretrain", "arm_c_pretrain_then_sft")
                  if o in d["models"] and B in d["models"] and "item_scores" in d["models"][o]
                  and "item_scores" in d["models"][B]]
        if others:
            items = json.load(open(os.path.join(ext, "generations_mixeval.json")))["items"]
            rows = []
            for o in others:
                sb, so = d["models"][B]["item_scores"], d["models"][o]["item_scores"]
                for split, name in (("mixeval", "Standard"), ("mixeval-hard", "Hard")):
                    diffs = [100 * (a - b) for it, a, b in zip(items, sb, so) if it["split"] == split]
                    lo, hi = boot_ci(lambda u: sum(u) / len(u), diffs)
                    rows.append([f"{B} − {o}", name, f"{sum(diffs) / len(diffs):+.2f}",
                                 f"[{lo:+.2f}, {hi:+.2f}]"])
            W("Paired difference in accuracy points, with a 95% bootstrap CI over items:\n")
            W(fmt_table(["comparison", "split", "Δ accuracy", "95% CI"], rows))
            W("")

    f = os.path.join(ext, "mtbench101.json")
    if os.path.exists(f):
        found = True
        d = json.load(open(f))
        W(f"### MT-Bench-101, single-turn (judge: {d['judge_model']}; 1-10)\n")
        rows = []
        for arm in [x for x in ARM_ORDER if x in d["models"]]:
            m = d["models"][arm]["metrics"]
            rows.append([arm, f"**{m['overall']:.2f}**", f"{m.get('turn_mean', float('nan')):.2f}"] +
                        [f"{m['per_task'].get(t, float('nan')):.2f}" for t in MTB_TASKS] +
                        [f"{m['n_turns_scored']}/{m['n_turns']}"])
        W(fmt_table(["model", "overall", "turn mean"] + MTB_TASKS + ["turns scored"], rows))
        B = "arm_b_sft_from_scratch"
        pairs = [(B, o) for o in ("arm_a_pretrain", "arm_c_pretrain_then_sft")
                 if B in d["models"] and o in d["models"]]
        if pairs:
            W("\nPaired difference in the official score, with a 95% bootstrap CI (dialogues "
              "resampled within each task):\n")
            W(fmt_table(["comparison", "Δ overall", "95% CI"],
                        [[f"{x} − {y}", f"{p:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"]
                         for x, y in pairs for p, lo, hi in [mtbench_paired(ext, d, x, y)]]))
        W("\nOfficial rubrics and aggregation (OpenCompass): each judged turn is scored 1-10, a "
          "dialogue takes its worst turn, a task averages its dialogues, and `overall` averages "
          "the 13 tasks. `turn mean` (not official) averages all judged turns without the worst-turn rule. 'Single-turn' (as in the paper): each judged turn is one prompt holding "
          "the gold earlier turns plus the current user message, and the model answers once.\n")

    f = os.path.join(ext, "alpacaeval.json")
    if os.path.exists(f):
        found = True
        d = json.load(open(f))
        W(f"### AlpacaEval 2.0 head-to-head (judge: `{d['judge']}`)\n")
        rows = []
        for base, r in d["vs"].items():
            rows.append([f"{d['model']} vs {base}", f"**{r['length_controlled_winrate']:.1f}%**",
                         f"{r['win_rate']:.1f}% ± {r['standard_error']:.1f}",
                         f"{r['win_margin']:+.1f}",
                         f"{int(r['n_wins'])} / {int(r['n_wins_base'])} / {int(r['n_draws'])}"])
        W(fmt_table(["comparison", "LC win rate", "raw win rate", "Δ win margin", "wins / losses / draws"],
                    rows))
        W("\n805 AlpacaEval instructions, with the baseline arm's outputs as the reference, as in "
          "the paper's \"FI win rate\" column. LC = length-controlled win rate (Dubois et al., "
          "2024). Δ win margin = wins minus losses, in points. AlpacaEval drops the few judgments "
          "where neither `m` nor `M` is among gpt-4o's top-5 tokens, so n is slightly under 805.\n")

    gens = sorted(glob.glob(os.path.join(ext, "generations_*.json")))
    if gens:
        W("### Generation behaviour on the external prompts\n")
        rows = []
        for g in gens:
            d = json.load(open(g))
            for arm in [x for x in ARM_ORDER if x in d["models"]]:
                ag = d["models"][arm]["aggregate"]
                rows.append([d["benchmark"], arm, f"{ag['terminated_frac']:.2f}",
                             f"{ag['mean_new_tokens']:.0f}", f"{ag['new_instruction_frac']:.2f}",
                             f"{ag['empty_frac']:.2f}", f"{ag['prompt_truncated_frac']:.3f}"])
        W(fmt_table(["benchmark", "model", "emits EOS", "mean new tokens", "starts new Instruction:",
                     "empty", "prompt truncated"], rows))
        W("\nOutput is cut where a model starts a new `Instruction:` pair, since what follows is a "
          "self-written prompt and not the answer.\n")

    if found:
        W("**Deviations from the paper's evaluation:** AlpacaEval is judged by `gpt-4o-2024-11-20` "
          "instead of GPT-4-Turbo, which OpenAI has retired; the prompt and logprob scoring are the "
          "official AlpacaEval 2.0 ones. Generation is capped at 512 new tokens, because the models "
          "have a 1024-token context. Longer prompts are left-truncated so the `Answer:` cue "
          "survives. 135M parameters and 1B tokens, against the paper's 1.8B and ~23-300B.\n")
    else:
        W("Not run yet: see `scripts/run_external_evals.sh`.\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default="results/REPORT.md")
    a = p.parse_args()
    L = []
    W = L.append

    W("# FineInstructions reproduction: pretraining format comparison\n")
    W("Re-implementation of the controlled, token-for-token experiment from "
      "*FineInstructions: Scaling Synthetic Instructions to Pre-Training Scale* "
      "(Patel, Raffel & Callison-Burch, [arXiv:2601.22146](https://arxiv.org/abs/2601.22146)), "
      "at single-GPU scale.\n")

    # ---------------- data ----------------
    W("## 1. Data\n")
    rows = []
    for arm in ("pretrain", "sft"):
        for split in ("train", "val"):
            f = f"data/tokens/{arm}.{split}.meta.json"
            if not os.path.exists(f):
                continue
            m = json.load(open(f))
            rows.append([arm, split, f"{m['total_tokens']/1e6:.1f}M", f"{m['n_docs']:,}",
                         f"{m['n_pairs']:,}", m["min_judge_score"], len(m["shards"])])
    if rows:
        W(fmt_table(["arm", "split", "tokens", "source docs", "instr pairs",
                     "judge>=", "shards"], rows))
        W("")
        pt = [r for r in rows if r[0] == "pretrain" and r[1] == "train"]
        sf = [r for r in rows if r[0] == "sft" and r[1] == "train"]
        if pt and sf:
            W(f"Both arms derive from the **same {pt[0][3]} source documents** "
              f"(a document is included iff it has at least one instruction pair with "
              f"Flow-Judge score >= 4, the paper's filter). Only the *format* differs.\n")

    # ---------------- runs ----------------
    W("## 2. Training runs\n")
    rows = []
    for arm in ARM_ORDER:
        rd = os.path.join(a.runs_dir, arm)
        cf = os.path.join(rd, "config.json")
        if not os.path.exists(cf):
            continue
        c = json.load(open(cf))
        train, evals = read_metrics(rd)
        last = train[-1] if train else {}
        done = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))
                if '"done"' in l]
        # `wall` restarts at 0 in each process, so sum the segments of a resumed run
        walls = [r["wall"] for r in train if "wall" in r]
        wall_h = sum(prev for prev, cur in zip(walls, walls[1:] + [0]) if cur < prev) / 3600
        rows.append([
            ARM_DESC.get(arm, arm),
            f"{c['params']['total']/1e6:.0f}M",
            f"{c['train_tokens']/1e9:.2f}B",
            c["total_steps"],
            f"{last.get('step','-')}",
            f"{last.get('loss', float('nan')):.3f}" if last else "-",
            f"{last.get('tok_per_s',0)/1e3:.1f}k",
            f"{wall_h:.1f}h" if done else "running",
        ])
    if rows:
        W(fmt_table(["run", "params", "token budget", "steps", "step reached",
                     "last train loss", "tok/s", "wall"], rows))
        W("")

    # final in-training eval
    rows = []
    for arm in ARM_ORDER:
        rd = os.path.join(a.runs_dir, arm)
        _, evals = read_metrics(rd)
        if not evals:
            continue
        e = evals[-1]["eval"]
        rows.append([arm, evals[-1]["step"]] +
                    [f"{e[k]['ppl']:.2f}" for k in ("pretrain_val", "sft_val") if k in e])
    if rows:
        W("### Held-out perplexity during training (last eval)\n")
        W(fmt_table(["run", "step", "pretrain_val ppl", "sft_val ppl"], rows))
        W("")

    # ---------------- external benchmarks (the paper's protocol) ----------------
    write_external(W, os.path.join(a.results_dir, "external"))

    W("## Supplementary: in-distribution diagnostics (not the paper's protocol)\n")
    W("Sections 4-7 are kept as diagnostics only. Perplexity and log-likelihood multiple "
      "choice are metrics the paper explicitly declines to use, and the prompts in sections 6-7 "
      "are held-out FineInstructions pairs: the same synthetic distribution arm B trains on, so "
      "those comparisons favour B by construction. Use section 3 for conclusions.\n")

    # ---------------- perplexity matrix ----------------
    pf = os.path.join(a.results_dir, "perplexity_matrix.json")
    if os.path.exists(pf):
        W("## 4. Cross-format held-out perplexity\n")
        data = json.load(open(pf))
        for scope in ("all_tokens", "answer_tokens_only"):
            sub = [r for r in data if r.get("scope") == scope]
            if not sub:
                continue
            models = sorted({r["model"] for r in sub})
            streams = sorted({r["stream"] for r in sub})
            rows = []
            for m in models:
                row = [m]
                for s in streams:
                    hit = [r for r in sub if r["model"] == m and r["stream"] == s]
                    row.append(f"{hit[0]['ppl']:.2f}" if hit else "-")
                rows.append(row)
            W(f"**scope: {scope}**\n")
            W(fmt_table(["model"] + streams, rows))
            W("")

    # ---------------- benchmarks ----------------
    bfs = sorted(glob.glob(os.path.join(a.results_dir, "benchmarks_*.json")))
    if bfs:
        W("## 5. Zero-shot benchmarks (length-normalized log-likelihood)\n")
        allrows = []
        for f in bfs:
            allrows += json.load(open(f))
        tasks = sorted({r["task"] for r in allrows})
        for fmt in sorted({r["prompt_format"] for r in allrows}):
            sub = [r for r in allrows if r["prompt_format"] == fmt]
            if not sub:
                continue
            models = sorted({r["model"] for r in sub})
            rows = []
            for m in models:
                row = [m]
                accs = []
                for t in tasks:
                    hit = [r for r in sub if r["model"] == m and r["task"] == t]
                    if hit:
                        row.append(f"{hit[0]['acc_norm']*100:.1f}")
                        accs.append(hit[0]["acc_norm"])
                    else:
                        row.append("-")
                row.append(f"**{sum(accs)/len(accs)*100:.1f}**" if accs else "-")
                rows.append(row)
            W(f"**prompt format: {fmt}** (acc_norm %)\n")
            W(fmt_table(["model"] + tasks + ["mean"], rows))
            W("")

    # ---------------- generations ----------------
    gfs = sorted(glob.glob(os.path.join(a.results_dir, "generations*.json")))
    for gi, f in enumerate(gfs):
        d = json.load(open(f))
        W(f"## 6{'abcdefgh'[gi]}. Free-form instruction following, held-out FineInstructions prompts (`{os.path.basename(f)}`, "
          f"prompt_style={d.get('prompt_style')})\n")
        keys = ["token_f1", "rouge_l", "terminated_frac", "mean_new_tokens",
                "distinct_3gram", "echoes_instruction_frac", "empty_frac"]
        rows = []
        for label, m in d["models"].items():
            ag = m["aggregate"]
            rows.append([label] + [f"{ag[k]:.3f}" if isinstance(ag.get(k), float) else "-"
                                   for k in keys])
        W(fmt_table(["model"] + keys, rows))
        W("")
        W("`terminated_frac` = fraction of generations that emitted EOS instead of "
          "running to the token cap (an instruction-following model knows when to stop). "
          "`echoes_instruction_frac` = fraction that emitted a new `Instruction:` header "
          "(a raw LM continuing the document rather than answering).\n")

    # ---------------- judge ----------------
    jf = os.path.join(a.results_dir, "judge.json")
    if os.path.exists(jf):
        d = json.load(open(jf))
        W(f"## 7. LLM-as-judge on held-out FineInstructions prompts (model: {d.get('judge_model')})\n")
        if "pairwise" in d:
            pw = d["pairwise"]
            A, B = pw["arm_a"], pw["arm_b"]
            W(f"**Pairwise win rate** ({A} vs {B}, both orientations, n={pw['n_judged']}):\n")
            W(fmt_table([A, B, "tie", "orientation agreement"],
                        [[f"{pw[f'win_rate_{A}']*100:.1f}%", f"{pw[f'win_rate_{B}']*100:.1f}%",
                          f"{pw['tie_rate']*100:.1f}%",
                          f"{pw['agreement_both_orientations']*100:.0f}%"]]))
            W("")
        if "absolute" in d:
            W("**Absolute helpfulness (1-10):**\n")
            W(fmt_table(["model", "mean score", "n"],
                        [[k, f"{v['mean_score']:.2f}", v["n"]]
                         for k, v in d["absolute"].items()]))
            W("")
    else:
        W("## 7. LLM-as-judge on held-out FineInstructions prompts\n")
        W("Not run (no Anthropic credential available in this environment). "
          "`src/evaluation/judge.py` implements the paper's judge protocols "
          "(AlpacaEval-style pairwise win rate + MT-Bench-style 1-10 scoring) over the "
          "Batch API; set `ANTHROPIC_API_KEY` and run the command in the README.\n")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[wrote {a.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
