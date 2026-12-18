"""Summarize results/exp04/*.json -> results/exp04/REPORT.md and summary.json.

Headline metrics (each model in its native prompt format, the paper's protocol; the
other format is in summary.json):
  IPT-9    mean of the Instruction-PT suite: 0-shot WinoGrande/PIQA/HellaSwag,
           5-shot ARC-e/ARC-c/BoolQ/SIQA/OBQA/MMLU (log-likelihood)
  GenMC-8  mean generative multiple-choice accuracy, 0-shot, on the 8 tasks used for RL
           (test splits)                                         -- in-domain for post-training
  GenMC-5s same, 5-shot
  MMLU-gen 0-shot generative MMLU                                 -- held out from RL
  GSM8K    5-shot CoT exact match                                 -- held out from RL
95% CIs: paired bootstrap over items against base model B (2,000 resamples).
"""
import glob, json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results/exp04")
IPT9 = ["ll/winogrande/0shot", "ll/piqa/0shot", "ll/hellaswag/0shot", "ll/arc_easy/5shot", "ll/arc_challenge/5shot",
        "ll/boolq/5shot", "ll/siqa/5shot", "ll/openbookqa/5shot", "ll/mmlu/5shot"]
RL8 = ["arc_easy", "arc_challenge", "openbookqa", "sciq", "boolq", "piqa", "siqa", "csqa"]
NATIVE = {"A": "plain"}


def native(label):
    return NATIVE.get(label.split("_")[0], "instruction")


def get(rows, key, fmt):
    r = rows.get(f"{key}/{fmt}") or (rows.get(f"{key}/plain") if key.startswith("ll/winogrande") else None)
    return r


def metrics(rows, fmt):
    out, per = {}, {}
    def agg(name, keys):
        rs = [get(rows, k, fmt) for k in keys]
        if all(rs):
            out[name] = sum(r["score"] for r in rs) / len(rs)
            per[name] = [r["per_item"] for r in rs]
    agg("IPT-9", IPT9)
    agg("GenMC-8", [f"gen/{t}/0shot" for t in RL8])
    agg("GenMC-8 5shot", [f"gen/{t}/5shot" for t in RL8])
    agg("MMLU-gen 0shot", ["gen/mmlu/0shot"])
    agg("MMLU-gen 5shot", ["gen/mmlu/5shot"])
    agg("GSM8K", ["gsm8k/gsm8k/5shot"])
    for k in IPT9 + ["ll/sciq/0shot", "ll/csqa/0shot"]:
        r = get(rows, k, fmt)
        if r: out[k] = r["score"]
    return out, per


def boot(pa, pb, n=2000):
    """task-averaged mean difference a-b with paired bootstrap within each task."""
    rng = random.Random(0)
    diffs = []
    for _ in range(n):
        tot = 0.0
        for xa, xb in zip(pa, pb):
            N = len(xa); idx = [rng.randrange(N) for _ in range(N)]
            tot += sum(xa[i] - xb[i] for i in idx) / N
        diffs.append(tot / len(pa))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main():
    models = {}
    for f in sorted(glob.glob(os.path.join(RES, "*.json"))):
        if f.endswith("summary.json"):
            continue
        d = json.load(open(f)); models[d["label"]] = d["rows"]
    summ, pers = {}, {}
    for lab, rows in models.items():
        m_nat, p_nat = metrics(rows, native(lab))
        m_oth, _ = metrics(rows, "plain" if native(lab) == "instruction" else "instruction")
        summ[lab] = {"native_format": native(lab), "native": m_nat, "other_format": m_oth}
        pers[lab] = p_nat
    cols = ["IPT-9", "GenMC-8", "GenMC-8 5shot", "MMLU-gen 0shot", "GSM8K"]
    lines = ["# Experiment 04: which 135M model is best?", "",
             "Each model in its native prompt format. Scores in %. CI = paired bootstrap 95% vs base B.", "",
             "| model | fmt | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    ref = pers.get("B", {})
    for lab in sorted(summ, key=lambda x: (x.split("_")[0], len(x), x)):
        cells = []
        for c in cols:
            v = summ[lab]["native"].get(c)
            if v is None:
                cells.append("—"); continue
            s = f"{v*100:.1f}"
            if lab != "B" and c in ref and c in pers[lab]:
                lo, hi = boot(pers[lab][c], ref[c], 500)
                s += f" [{lo*100:+.1f},{hi*100:+.1f}]"
            cells.append(s)
        lines.append(f"| {lab} | {summ[lab]['native_format']} | " + " | ".join(cells) + " |")
    lines += ["", "Per-task log-likelihood scores (native format):", "",
              "| model | " + " | ".join(k.split('/')[1] + ' ' + k.split('/')[2] for k in IPT9) + " |",
              "|---|" + "---|" * len(IPT9)]
    for lab in sorted(summ, key=lambda x: (x.split("_")[0], len(x), x)):
        lines.append(f"| {lab} | " + " | ".join(f"{summ[lab]['native'].get(k, float('nan'))*100:.1f}" for k in IPT9) + " |")
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summ, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
