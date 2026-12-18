"""Experiment 03 report: the FineInstructions paper's benchmarks on Aman's 135M models.

Reads results/{generations_*,mixeval,mtbench101,alpacaeval}.json and writes results/REPORT.md
plus results/summary.json (the headline numbers, for the slides). Comparison: sft_low - raw,
paired over items, with 95% percentile-bootstrap CIs.

    python3 src/report.py [--dir results]
"""
import argparse, json, os, random
from collections import defaultdict

ARMS = ["raw", "sft_low"]
X, Y = "sft_low", "raw"  # reported difference: X - Y
N_BOOT = 2000
MTB_TASKS = ["CM", "SI", "AR", "TS", "CC", "CR", "FR", "SC", "SA", "MR", "GR", "IC", "PI"]


def boot(stat, units, seed=0):
    rng = random.Random(seed)
    vals = sorted(stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(N_BOOT))
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def mtbench_paired(items, vx, vy):
    """Official-score difference x - y; CI resamples dialogues within each task."""
    dia = defaultdict(lambda: [[], []])
    for it, a, b in zip(items, vx, vy):
        if a is not None and b is not None:
            dia[(it["task"], it["multi_id"])][0].append(a)
            dia[(it["task"], it["multi_id"])][1].append(b)
    by_task = defaultdict(list)
    for (task, _), (a, b) in dia.items():
        by_task[task].append(min(a) - min(b))
    point = sum(sum(v) / len(v) for v in by_task.values()) / len(by_task)
    rng = random.Random(0)
    vals = sorted(sum(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for v in by_task.values())
                  / len(by_task) for _ in range(N_BOOT))
    return point, vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


TEMPLATE_DESC = {"chatml": "ChatML (`<|im_start|>user ... <|im_end|><|im_start|>assistant`)",
                 "instruction": "`Instruction: {prompt}\\n\\nAnswer: `"}


def template_note(D):
    """Which prompt template each arm got, read from the generation files."""
    f = f"{D}/generations_mixeval.json"
    t = json.load(open(f)).get("template", "chatml") if os.path.exists(f) else "chatml"
    if isinstance(t, dict):
        return ("Each arm is prompted in its own format, as in the paper (§4.3): " +
                "; ".join(f"`{arm}` in {TEMPLATE_DESC.get(v, v)}" for arm, v in t.items()))
    return (f"Every prompt, for both arms, is wrapped in {TEMPLATE_DESC.get(t, t)} "
            "(`sft_low`'s training format; the paper would prompt the raw arm with `Instruction:`/`Answer:`)")


def main():
    global X, Y, ARMS
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    p.add_argument("--x", default=X, help="treatment arm label")
    p.add_argument("--y", default=Y, help="baseline arm label")
    p.add_argument("--title", default=None)
    a = p.parse_args()
    X, Y = a.x, a.y
    if X not in ARMS or Y not in ARMS:
        ARMS = [Y, X]
    D = a.dir
    L, S = [], {}
    W = L.append
    W(f"# {a.title or 'Experiment 03: FineInstructions benchmarks on Aman' + chr(39) + 's 135M models'}\n")
    W("Aman's `raw_135m` (raw documents) and `sft_low_135m` (the same sources as ChatML "
      "instruction/answer pairs), both SmolLM2-135M trained from random init, evaluated with the "
      "FineInstructions paper's protocol (arXiv:2601.22146, Table 1): MixEval, MT-Bench-101 "
      f"(single-turn) and AlpacaEval 2.0. {template_note(D)}, "
      "decoded greedily, at most 512 new tokens inside a 2048-token context. Differences are "
      f"`{X} - {Y}`, paired over items, 95% bootstrap CIs ({N_BOOT} resamples). One training seed per arm.\n")

    f = f"{D}/mixeval.json"
    if os.path.exists(f):
        d = json.load(open(f))
        W(f"## MixEval 2024-08-11 (parser/judge: {d['judge_model']}; accuracy %)\n")
        rows = []
        for arm in [x for x in ARMS if x in d["models"]]:
            m = d["models"][arm]["metrics"]
            s, h = m["mixeval"], m["mixeval-hard"]
            rows.append([arm, f"**{s['overall']:.1f}**", f"**{h['overall']:.1f}**", f"{s['free_form']:.1f}",
                         f"{s['multiple_choice']:.1f}", f"{h['free_form']:.1f}", f"{h['multiple_choice']:.1f}",
                         m["n_unparsed"]])
            S.setdefault(arm, {}).update(mixeval_std=s["overall"], mixeval_hard=h["overall"],
                                         mixeval_std_ff=s["free_form"], mixeval_std_mc=s["multiple_choice"])
        W(table(["model", "Standard", "Hard", "Std free-form", "Std MC", "Hard free-form", "Hard MC",
                 "unparsed"], rows))
        if all(x in d["models"] for x in (X, Y)):
            items = json.load(open(f"{D}/generations_mixeval.json"))["items"]
            sx, sy = d["models"][X]["item_scores"], d["models"][Y]["item_scores"]
            rows = []
            for split, name in (("mixeval", "Standard"), ("mixeval-hard", "Hard")):
                diffs = [100 * (u - v) for it, u, v in zip(items, sx, sy) if it["split"] == split]
                lo, hi = boot(lambda z: sum(z) / len(z), diffs)
                pt = sum(diffs) / len(diffs)
                rows.append([name, len(diffs), f"{pt:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]"])
                S.setdefault("diff", {})[f"mixeval_{'std' if split == 'mixeval' else 'hard'}"] = [pt, lo, hi]
            W(f"\nPaired difference `{X} - {Y}` in accuracy points:\n")
            W(table(["split", "n", "Δ", "95% CI"], rows))
            # letter bias on multiple choice: share of the most-picked option
            for arm in (X, Y):
                v = [vv for it, vv in zip(items, d["models"][arm]["verdicts"])
                     if it["problem_type"] == "multiple-choice"]
                top = max(set(v), key=v.count)
                S[arm]["mc_top_letter"] = [top, 100 * v.count(top) / len(v)]
            W(f"\nMost-picked multiple-choice option: " + "; ".join(
                f"{arm} picks {S[arm]['mc_top_letter'][0]} for {S[arm]['mc_top_letter'][1]:.0f}%" for arm in (Y, X)) + ".\n")

    f = f"{D}/mtbench101.json"
    if os.path.exists(f):
        d = json.load(open(f))
        W(f"## MT-Bench-101, single-turn (judge: {d['judge_model']}; 1-10)\n")
        rows = []
        for arm in [x for x in ARMS if x in d["models"]]:
            m = d["models"][arm]["metrics"]
            rows.append([arm, f"**{m['overall']:.2f}**", f"{m['turn_mean']:.2f}"] +
                        [f"{m['per_task'].get(t, float('nan')):.2f}" for t in MTB_TASKS] +
                        [f"{m['n_turns_scored']}/{m['n_turns']}"])
            S.setdefault(arm, {}).update(mtbench=m["overall"], mtbench_turn_mean=m["turn_mean"])
        W(table(["model", "overall", "turn mean"] + MTB_TASKS + ["turns scored"], rows))
        if all(x in d["models"] for x in (X, Y)):
            items = json.load(open(f"{D}/generations_mtbench101.json"))["items"]
            pt, lo, hi = mtbench_paired(items, d["models"][X]["verdicts"], d["models"][Y]["verdicts"])
            S.setdefault("diff", {})["mtbench"] = [pt, lo, hi]
            W(f"\nPaired difference `{X} - {Y}` in the official score: **{pt:+.3f}** [{lo:+.3f}, {hi:+.3f}] "
              "(dialogues resampled within task). Official aggregation: a dialogue scores its worst "
              "turn, a task averages its dialogues, overall averages the 13 tasks.\n")

    f = f"{D}/alpacaeval.json"
    if os.path.exists(f):
        d = json.load(open(f))
        W(f"## AlpacaEval 2.0 head-to-head (judge: `{d['judge']}`)\n")
        rows = []
        for base, r in d["vs"].items():
            rows.append([f"{d['model']} vs {base}", f"**{r['length_controlled_winrate']:.1f}%**",
                         f"{r['win_rate']:.1f}% ± {r['standard_error']:.1f}", f"{r['win_margin']:+.1f}",
                         f"{int(r['n_wins'])} / {int(r['n_wins_base'])} / {int(r['n_draws'])}"])
            S["alpacaeval"] = dict(lc=r["length_controlled_winrate"], wr=r["win_rate"],
                                   se=r["standard_error"], wins=int(r["n_wins"]),
                                   losses=int(r["n_wins_base"]), draws=int(r["n_draws"]))
        W(table(["comparison", "LC win rate", "raw win rate", "Δ win margin", "wins / losses / draws"], rows))
        W("\nThe 805 AlpacaEval instructions, with `raw`'s outputs as the reference (the paper's "
          "\"FI win rate\"). LC = length-controlled win rate. 50% = no preference.\n")

    rows = []
    for b in ("mixeval", "mtbench101", "alpacaeval"):
        f = f"{D}/generations_{b}.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        for arm in [x for x in ARMS if x in d["models"]]:
            ag = d["models"][arm]["aggregate"]
            rows.append([b, arm, d["n_items"], f"{100 * ag['terminated_frac']:.1f}%", f"{ag['mean_new_tokens']:.0f}",
                         f"{100 * ag['empty_frac']:.1f}%", f"{100 * ag['prompt_truncated_frac']:.2f}%",
                         f"{ag['seconds'] / 60:.1f}"])
            S.setdefault(arm, {})[f"eos_{b}"] = 100 * ag["terminated_frac"]
            S[arm][f"tokens_{b}"] = ag["mean_new_tokens"]
            S[arm]["gen_minutes"] = S[arm].get("gen_minutes", 0) + ag["seconds"] / 60
    if rows:
        W("## Generation behaviour\n")
        W(table(["benchmark", "model", "prompts", "emits EOS", "mean new tokens", "empty",
                 "prompt truncated", "minutes"], rows))
        W("\nGreedy, batch 16, bf16, Hugging Face transformers on one RTX 3090.\n")

    open(f"{D}/REPORT.md", "w").write("\n".join(L))
    json.dump(S, open(f"{D}/summary.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
