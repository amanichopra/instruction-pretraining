"""Part A: endpoint generation evals on the two FINAL SmolLM2-135M arms.

Runs four suites through the completions API (greedy + tuned sampling), with the
sft_low arm additionally probed in ChatML. Writes raw per-example results and
aggregates to artifacts/eval/endpoint/. Nothing here loads weights — it only
invokes the live inference components.

Suites:
  1. toy      - 7 numeric toy ICL families (probes.py), + a 0/2/4-shot slope
  2. elemental- ElementalTask string-op adaptation (elemental.py), atomic vs composite
  3. instruct - hand-authored instruction-following suite (instruction_suite.jsonl)
  4. (repetition metrics are attached to every generation above)
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.PROJECT_ROOT / "artifacts" / "eval" / "endpoint"
ARMS = ("raw", "sft_low")


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _run_probe_suite(rows, arm, fmt, decode, max_tokens, stop, progress_every=200):
    """Generate + score a probe suite (toy or elemental) for one arm/format/decode."""
    results = []
    t0 = time.time()
    for i, probe in enumerate(rows):
        prompt = C.chatml(probe["prompt"]) if fmt == "chatml" else probe["prompt"]
        use_stop = C.CHATML_STOP if fmt == "chatml" else stop
        text, _ = C.complete(C.ICS[arm], prompt, max_tokens=max_tokens, stop=use_stop, **decode)
        sc = C.score(text, probe["answers"], case_sensitive=probe.get("case_sensitive", False))
        rep = C.repetition_metrics(text)
        results.append({"id": probe["id"], "family": probe["family"],
                        "task_kind": probe.get("task_kind"), "spaced": probe.get("spaced"),
                        **sc, "repetition": rep})
        if (i + 1) % progress_every == 0:
            print(f"    {arm}/{fmt} {i+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    return results


def _aggregate_by_family(results):
    fam = defaultdict(list)
    for r in results:
        fam[r["family"]].append(r)
    out = {}
    for f, rs in fam.items():
        out[f] = {"n": len(rs), "accuracy": _mean(r["correct"] for r in rs),
                  "full_response_accuracy": _mean(r["full_response_correct"] for r in rs),
                  "empty_output_rate": _mean(r["empty_output"] for r in rs),
                  "looping_rate": _mean(r["repetition"]["looping"] for r in rs),
                  "mean_distinct_2": _mean(r["repetition"]["distinct_2"] for r in rs)}
    return out


def run_toy(per_family, decode_name, decode):
    print(f"[toy] per_family={per_family} decode={decode_name}")
    rows = C.toy_probes(per_family=per_family, demonstrations=4)
    suite = {}
    for arm in ARMS:
        # ChatML is meaningless for few-shot ICL (it would wrap the demonstrations in a
        # chat turn), so toy/elemental use the plain completion format only. ChatML is
        # exercised in the instruction suite, where it matches how sft_low was trained.
        for fmt in ["completion"]:
            print(f"  arm={arm} fmt={fmt}")
            res = _run_probe_suite(rows, arm, fmt, decode, max_tokens=16, stop=["\n"])
            suite[f"{arm}:{fmt}"] = {"by_family": _aggregate_by_family(res),
                                     "overall_accuracy": _mean(r["correct"] for r in res),
                                     "results": res}
    return suite


def run_toy_shots(per_family, decode):
    """ICL slope: 0/2/4-shot toy accuracy (greedy, completion format)."""
    print("[toy-shots] 0/2/4-shot ICL slope")
    out = {}
    for shots in (0, 2, 4):
        rows = C.toy_probes_shots(per_family=per_family, demonstrations=shots)
        for arm in ARMS:
            res = _run_probe_suite(rows, arm, "completion", decode, max_tokens=16, stop=["\n"])
            out.setdefault(arm, {})[str(shots)] = {
                "overall_accuracy": _mean(r["correct"] for r in res),
                "by_family": {f: v["accuracy"] for f, v in _aggregate_by_family(res).items()}}
    return out


def run_elemental(per_family, decode_name, decode):
    print(f"[elemental] per_family={per_family} decode={decode_name}")
    rows = C.elemental_probes(per_family=per_family, demonstrations=5)
    suite = {}
    for arm in ARMS:
        print(f"  arm={arm} fmt=completion")
        res = _run_probe_suite(rows, arm, "completion", decode, max_tokens=24, stop=["\n"])
        by_fam = _aggregate_by_family(res)
        atomic = _mean(r["correct"] for r in res if r["task_kind"] == "atomic")
        composite = _mean(r["correct"] for r in res if r["task_kind"] == "composite")
        plain = _mean(r["correct"] for r in res if not r["spaced"])
        spaced = _mean(r["correct"] for r in res if r["spaced"])
        suite[f"{arm}:completion"] = {"by_family": by_fam,
            "overall_accuracy": _mean(r["correct"] for r in res),
            "atomic_accuracy": atomic, "composite_accuracy": composite,
            "plain_accuracy": plain, "spaced_accuracy": spaced, "results": res}
    return suite


def _check_instruction(text, check):
    low = text.lower()
    t = check["type"]
    if t == "contains_any":
        return any(v.lower() in low for v in check["values"])
    if t == "contains_all":
        return all(v.lower() in low for v in check["values"])
    if t == "min_distinct_from":
        return sum(1 for v in check["values"] if v.lower() in low) >= check["min"]
    return False


def run_instructions(decode_name, decode):
    print(f"[instruct] decode={decode_name}")
    rows = [json.loads(l) for l in (Path(__file__).resolve().parent / "instruction_suite.jsonl").read_text().splitlines() if l.strip()]
    suite = {}
    for arm in ARMS:
        formats = ["completion"] + (["chatml"] if arm == "sft_low" else [])
        for fmt in formats:
            res = []
            for row in rows:
                prompt = C.chatml(row["prompt"]) if fmt == "chatml" else row["prompt"]
                stop = C.CHATML_STOP if fmt == "chatml" else None
                text, _ = C.complete(C.ICS[arm], prompt, max_tokens=64, stop=stop, **decode)
                correct = _check_instruction(text, row["check"])
                # "echoed" = model largely restated the prompt instead of answering.
                echoed = row["prompt"].lower()[:20] in text.lower()
                rep = C.repetition_metrics(text)
                res.append({"id": row["id"], "category": row["category"], "prompt": row["prompt"],
                            "prediction": text, "correct": correct, "echoed_prompt": echoed,
                            "repetition": rep})
            by_cat = defaultdict(list)
            for r in res:
                by_cat[r["category"]].append(r)
            suite[f"{arm}:{fmt}"] = {
                "overall_accuracy": _mean(r["correct"] for r in res),
                "echo_rate": _mean(r["echoed_prompt"] for r in res),
                "looping_rate": _mean(r["repetition"]["looping"] for r in res),
                "by_category": {c: _mean(r["correct"] for r in rs) for c, rs in by_cat.items()},
                "results": res}
    return suite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suites", nargs="+",
                   default=["toy", "toy_shots", "elemental", "instruct"],
                   choices=["toy", "toy_shots", "elemental", "instruct"])
    p.add_argument("--toy-per-family", type=int, default=128)
    p.add_argument("--elemental-per-family", type=int, default=64)
    p.add_argument("--decodes", nargs="+", default=["greedy", "sampled"],
                   choices=["greedy", "sampled"])
    p.add_argument("--smoke", action="store_true", help="tiny per-family counts for a fast check")
    args = p.parse_args()

    if args.smoke:
        args.toy_per_family, args.elemental_per_family = 4, 2

    OUT.mkdir(parents=True, exist_ok=True)
    decodes = {"greedy": C.GREEDY, "sampled": C.SAMPLED}

    if "toy" in args.suites:
        for dn in args.decodes:
            res = run_toy(args.toy_per_family, dn, decodes[dn])
            (OUT / f"toy_{dn}.json").write_text(json.dumps(res, indent=2))
    if "toy_shots" in args.suites:
        res = run_toy_shots(max(32, args.toy_per_family // 2), C.GREEDY)
        (OUT / "toy_shots.json").write_text(json.dumps(res, indent=2))
    if "elemental" in args.suites:
        for dn in args.decodes:
            res = run_elemental(args.elemental_per_family, dn, decodes[dn])
            (OUT / f"elemental_{dn}.json").write_text(json.dumps(res, indent=2))
    if "instruct" in args.suites:
        for dn in args.decodes:
            res = run_instructions(dn, decodes[dn])
            (OUT / f"instruct_{dn}.json").write_text(json.dumps(res, indent=2))
    print("Part A done ->", OUT)


if __name__ == "__main__":
    main()
