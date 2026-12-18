"""Is the instruction-format model (B, "sft_low") better than raw (A) on benchmarks they never saw?

Reads results/exp04_existing/{A,B,C}.json (src/evaluation/suite.py) and writes REPORT.md + compare.json.
For every benchmark: score of each model in its own training format (A plain, B/C Instruction:/Answer:,
the FineInstructions paper protocol) and the paired difference with a 95% bootstrap CI (2,000
resamples over items). Also reports the same-prompt comparison (both models given the same format),
which separates "knows more" from "is asked in a familiar way".
"""
import json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "results/exp04_existing")
NATIVE = {"A": "plain", "B": "instruction", "C": "instruction"}
NAMES = {"winogrande": "WinoGrande", "piqa": "PIQA", "hellaswag": "HellaSwag", "arc_easy": "ARC-Easy",
         "arc_challenge": "ARC-Challenge", "boolq": "BoolQ", "siqa": "SIQA", "openbookqa": "OpenBookQA",
         "mmlu": "MMLU", "sciq": "SciQ", "csqa": "CommonsenseQA", "blimp": "BLiMP"}
CHANCE = {"winogrande": 50, "piqa": 50, "hellaswag": 25, "arc_easy": 25, "arc_challenge": 25, "boolq": 50,
          "siqa": 33.3, "openbookqa": 25, "mmlu": 25, "sciq": 25, "csqa": 20, "blimp": 50}


def boot(a, b, n=2000):
    rng = random.Random(0); N = len(a); d = [x - y for x, y in zip(a, b)]
    s = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, s[int(0.025 * n)], s[int(0.975 * n)]


def row(rows, fam, task, k, fmt):
    if fam == "blimp":
        return rows.get("blimp/blimp/0shot/none")
    if task == "winogrande":
        fmt = "plain"
    return rows.get(f"{fam}/{task}/{k}shot/{fmt}")


def main():
    M = {}
    for lab in ("A", "B", "C"):
        f = os.path.join(RES, f"{lab}.json")
        if os.path.exists(f) and os.path.exists(f + ".done"):   # only finished evals
            M[lab] = json.load(open(f))["rows"]
    if not {"A", "B"} <= set(M):
        sys.exit("need A and B results")
    plan = [("ll", t, k) for t, k in [("winogrande", 0), ("piqa", 0), ("hellaswag", 0), ("arc_easy", 5),
            ("arc_challenge", 5), ("boolq", 5), ("siqa", 5), ("openbookqa", 5), ("mmlu", 5), ("sciq", 0),
            ("csqa", 0), ("arc_easy", 0), ("arc_challenge", 0), ("boolq", 0), ("siqa", 0), ("openbookqa", 0)]]
    plan += [("gen", t, k) for k in (0, 5) for t in ("arc_easy", "arc_challenge", "openbookqa", "sciq", "boolq",
                                                       "piqa", "siqa", "csqa", "mmlu")]
    plan += [("blimp", "blimp", 0)]
    out, lines = [], []
    hdr = ("| benchmark | shots | chance | A raw | B sft | B − A [95% CI] | same prompt: B − A (plain) "
           "| same prompt: B − A (instruction) |" + (" C | " if "C" in M else ""))
    lines += ["# Extra benchmarks: B (instruction format, \"sft_low\") vs A (raw), 135M, 1B tokens", "",
              "Each model in its own training format (A plain `Question: … Answer:`, B `Instruction: … Answer:`)",
              "unless noted. Accuracy %, full test/validation splits. CI: paired bootstrap over items.",
              "**ll** = log-likelihood choice (lm-eval-harness style, acc_norm; MMLU/WinoGrande/BLiMP acc).",
              "**gen** = generative: options listed with letters, the model must write the letter (greedy).", "",
              hdr, "|---|---|---|---|---|---|---|---|" + ("---|" if "C" in M else "")]
    for fam, t, k in plan:
        ra, rb = row(M["A"], fam, t, k, NATIVE["A"]), row(M["B"], fam, t, k, NATIVE["B"])
        if not (ra and rb):
            continue
        d, lo, hi = boot(rb["per_item"], ra["per_item"])
        sig = "**" if lo > 0 or hi < 0 else ""
        same = []
        for f in ("plain", "instruction"):
            xa, xb = row(M["A"], fam, t, k, f), row(M["B"], fam, t, k, f)
            if xa and xb and fam != "blimp" and t != "winogrande":
                dd, l2, h2 = boot(xb["per_item"], xa["per_item"], 1000)
                same.append(f"{dd*100:+.1f} [{l2*100:+.1f}, {h2*100:+.1f}]")
            else:
                same.append("—")
        c = ""
        if "C" in M:
            rc = row(M["C"], fam, t, k, NATIVE["C"])
            c = f" {rc['score']*100:.1f} |" if rc else " — |"
        name = ("gen " if fam == "gen" else "") + NAMES[t]
        lines.append(f"| {name} | {k} | {CHANCE[t]} | {ra['score']*100:.1f} | {rb['score']*100:.1f} | "
                     f"{sig}{d*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]{sig} | {same[0]} | {same[1]} |{c}")
        out.append(dict(family=fam, task=t, shots=k, A=ra["score"], B=rb["score"], diff=d, lo=lo, hi=hi,
                        C=(row(M["C"], fam, t, k, NATIVE["C"]) or {}).get("score") if "C" in M else None,
                        A_valid=ra.get("valid_rate"), B_valid=rb.get("valid_rate")))
    # summary
    def mean(sel, key):
        v = [o[key] for o in out if sel(o) and o[key] is not None]
        return sum(v) / len(v) * 100 if v else float("nan")
    ipt = lambda o: o["family"] == "ll" and (o["task"], o["shots"]) in {("winogrande", 0), ("piqa", 0), ("hellaswag", 0),
          ("arc_easy", 5), ("arc_challenge", 5), ("boolq", 5), ("siqa", 5), ("openbookqa", 5), ("mmlu", 5)}
    g0 = lambda o: o["family"] == "gen" and o["shots"] == 0
    g5 = lambda o: o["family"] == "gen" and o["shots"] == 5
    wins = sum(o["lo"] > 0 for o in out); losses = sum(o["hi"] < 0 for o in out)
    lines += ["", "## Summary", "",
              "| average | A raw | B sft | B − A |" + (" C |" if "C" in M else ""), "|---|---|---|---|" + ("---|" if "C" in M else "")]
    for name, sel in [("Instruction-PT paper suite (9 tasks, log-likelihood)", ipt),
                      ("Generative MC, 0-shot (9 tasks)", g0), ("Generative MC, 5-shot (9 tasks)", g5)]:
        a, b = mean(sel, "A"), mean(sel, "B")
        lines.append(f"| {name} | {a:.1f} | {b:.1f} | {b-a:+.1f} |" + (f" {mean(sel, 'C'):.1f} |" if "C" in M else ""))
    lines += ["", f"B significantly better on **{wins}** of {len(out)} benchmark rows, significantly worse on "
              f"**{losses}**, the rest within noise.", ""]
    gv = [o for o in out if o["family"] == "gen" and o["shots"] == 0]
    if gv:
        lines.append("Valid-letter rate, generative 0-shot (how often the answer is a letter at all): "
                     f"A {sum(o['A_valid'] for o in gv)/len(gv)*100:.0f}%, B {sum(o['B_valid'] for o in gv)/len(gv)*100:.0f}%.")
    bl = M["A"].get("blimp/blimp/0shot/none"), M["B"].get("blimp/blimp/0shot/none")
    if all(bl):
        lines += ["", "BLiMP by field (A / B): " + ", ".join(
            f"{f} {bl[0]['by_field'][f]*100:.1f} / {bl[1]['by_field'][f]*100:.1f}" for f in bl[0]["by_field"])]
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(RES, "compare.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
