"""Analyze lm-eval --log_samples output for the SmolLM2 arms.

Answers: *why* do the generative scores differ? Computes, per arm per task:
 - output length (mean words/chars),
 - looping rate (repeated 4-grams),
 - for mmlu_generative: how often the output even contains a bare A/B/C/D letter
   (the thing exact_match needs) vs emits prose -> explains sft_low's 0.0,
 - a few verbatim example outputs.

Usage: python analyze_samples.py /path/to/lm_eval_results
Expects <root>/{raw,sft_low}/<model_dir>/samples_<task>_*.jsonl
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def iter_samples(arm_dir):
    """Yield (task, record) for every non-checkpoint samples_*.jsonl under arm_dir."""
    for f in sorted(Path(arm_dir).rglob("samples_*.jsonl")):
        if "checkpoint" in str(f):
            continue
        task = re.sub(r"^samples_(.*)_\d{4}-\d\d-\d\dT.*\.jsonl$", r"\1", f.name)
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                yield task, json.loads(line)
            except json.JSONDecodeError:
                continue  # skip truncated/partial lines


def resp_text(rec):
    fr = rec.get("filtered_resps") or rec.get("resps") or []
    # resps can be [[str]] or [str]
    while isinstance(fr, list) and fr and isinstance(fr[0], list):
        fr = fr[0]
    return fr[0] if (isinstance(fr, list) and fr) else (fr if isinstance(fr, str) else "")


def looping(text, n=4, thresh=3):
    toks = text.split()
    grams = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return bool(grams and max(Counter(grams).values()) >= thresh)


LETTER = re.compile(r"\b([ABCD])\b")


def analyze_arm(arm_dir):
    agg = defaultdict(lambda: {"n": 0, "chars": 0, "words": 0, "loop": 0,
                               "has_letter": 0, "letter_first": 0, "em": 0.0})
    examples = defaultdict(list)
    for task, rec in iter_samples(arm_dir):
        t = "mmlu_generative" if task.endswith("_generative") or "mmlu" in task else task
        txt = resp_text(rec)
        a = agg[t]
        a["n"] += 1
        a["chars"] += len(txt)
        a["words"] += len(txt.split())
        a["loop"] += looping(txt)
        em = rec.get("exact_match")
        if isinstance(em, (int, float)):
            a["em"] += em
        if t == "mmlu_generative":
            m = LETTER.search(txt)
            a["has_letter"] += bool(m)
            # does the FIRST token look like a bare letter answer?
            first = txt.strip().split()[0].strip(".:)") if txt.strip() else ""
            a["letter_first"] += (first in ("A", "B", "C", "D"))
        if len(examples[t]) < 4:
            examples[t].append({"target": rec.get("target"), "out": txt[:160]})
    return agg, examples


def pct(x, n):
    return f"{100*x/n:.1f}%" if n else "-"


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = {}
    for arm in ("raw", "sft_low"):
        d = root / arm
        if not d.is_dir():
            continue
        agg, examples = analyze_arm(d)
        report[arm] = {"agg": agg, "examples": examples}

    for task in ("ifeval", "truthfulqa_gen", "mmlu_generative"):
        print(f"\n{'='*70}\n{task}\n{'='*70}")
        for arm in ("raw", "sft_low"):
            a = report.get(arm, {}).get("agg", {}).get(task)
            if not a or not a["n"]:
                continue
            n = a["n"]
            line = (f"  {arm:8s} n={n:5d} mean_words={a['words']/n:6.1f} "
                    f"loop={pct(a['loop'],n):>6} em={a['em']/n:.3f}")
            if task == "mmlu_generative":
                line += f" has_letter={pct(a['has_letter'],n):>6} letter_first={pct(a['letter_first'],n):>6}"
            print(line)
        # a couple example outputs per arm
        for arm in ("raw", "sft_low"):
            exs = report.get(arm, {}).get("examples", {}).get(task, [])[:2]
            for e in exs:
                print(f"    [{arm}] target={e['target']!r} out={e['out']!r}")


if __name__ == "__main__":
    main()
