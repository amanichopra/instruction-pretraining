"""Merge Part A (endpoint) + Part B (GPU job) eval JSON into report-ready tables.

Reads artifacts/eval/endpoint/*.json and (if present) artifacts/eval/gpu/*.json, and
writes artifacts/eval/summary.json plus markdown tables to stdout. The report
(docs/eval_report.md) embeds these tables; the notebook can call summarize() live.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = ROOT / "artifacts" / "eval" / "endpoint"
GPU = ROOT / "artifacts" / "eval" / "gpu"
ARMS = ("raw", "sft_low")
sys.path.insert(0, str(ROOT / "src"))


def _truncate(s, n=140):
    s = (s or "").replace("\n", "\\n").strip()
    return s if len(s) <= n else s[:n] + "…"


def _ok(b):
    return "✓" if b else "✗"


def _load(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _fmt(x, p=3):
    return f"{x:.{p}f}" if isinstance(x, (int, float)) else str(x)


def toy_tables():
    blocks = []
    for dn in ("greedy", "sampled"):
        d = _load(ENDPOINT / f"toy_{dn}.json")
        if not d:
            continue
        fams = sorted(next(iter(d.values()))["by_family"])
        rows = []
        for key, v in d.items():
            rows.append([key, _fmt(v["overall_accuracy"])] +
                        [_fmt(v["by_family"][f]["accuracy"], 2) for f in fams])
        blocks.append(f"**Toy ICL probes — {dn}** (4-shot, 128/family)\n\n" +
                      md_table(["model:fmt", "overall"] + fams, rows))
    return "\n\n".join(blocks)


def toy_shots_table():
    d = _load(ENDPOINT / "toy_shots.json")
    if not d:
        return ""
    rows = [[arm] + [_fmt(d[arm][s]["overall_accuracy"]) for s in ("0", "2", "4")] for arm in d]
    return "**Toy ICL slope (overall accuracy vs #demonstrations, greedy)**\n\n" + \
        md_table(["model", "0-shot", "2-shot", "4-shot"], rows)


def elemental_tables():
    blocks = []
    for dn in ("greedy", "sampled"):
        d = _load(ENDPOINT / f"elemental_{dn}.json")
        if not d:
            continue
        rows = [[k, _fmt(v["overall_accuracy"]), _fmt(v["atomic_accuracy"]),
                 _fmt(v["composite_accuracy"]), _fmt(v["plain_accuracy"]), _fmt(v["spaced_accuracy"])]
                for k, v in d.items()]
        blocks.append(f"**ElementalTask string ops — {dn}** (5-shot, 64/family)\n\n" +
                      md_table(["model:fmt", "overall", "atomic", "composite", "plain", "spaced"], rows))
    return "\n\n".join(blocks)


def instruct_tables():
    blocks = []
    for dn in ("greedy", "sampled"):
        d = _load(ENDPOINT / f"instruct_{dn}.json")
        if not d:
            continue
        rows = [[k, _fmt(v["overall_accuracy"]), _fmt(v["echo_rate"]), _fmt(v["looping_rate"])]
                for k, v in d.items()]
        blocks.append(f"**Instruction following — {dn}** (30 prompts)\n\n" +
                      md_table(["model:fmt", "accuracy", "echo_rate", "looping_rate"], rows))
    return "\n\n".join(blocks)


def perplexity_table():
    data = _load(GPU / "sweep_all.json")
    if not data:
        return "_(GPU perplexity sweep not yet available)_"
    rows = []
    for rec in sorted(data, key=lambda r: (r["arm"], r["step"])):
        ppl = rec["perplexity"]
        rows.append([rec["arm"], rec["step"], f'{rec["tokens"]/1e9:.3f}B',
                     _fmt(ppl["raw"]["perplexity"], 2), _fmt(ppl["sft_low"]["perplexity"], 2),
                     _fmt(ppl["sft_high"]["perplexity"], 2)])
    return "**Held-out perplexity by checkpoint** (lower = better)\n\n" + \
        md_table(["arm", "step", "tokens", "ppl(raw)", "ppl(sft_low)", "ppl(sft_high)"], rows)


def acquisition_table():
    data = _load(GPU / "sweep_all.json")
    if not data:
        return "_(GPU acquisition sweep not yet available)_"
    rows = []
    for rec in sorted(data, key=lambda r: (r["arm"], r["step"])):
        toy = rec["toy_accuracy"]
        rows.append([rec["arm"], rec["step"],
                     _fmt(sum(toy.values()) / len(toy)),
                     _fmt(sum(rec["elemental_accuracy"].values()) / len(rec["elemental_accuracy"]))])
    return "**Checkpoint skill sweep (greedy, in-job HF generation)**\n\n" + \
        md_table(["arm", "step", "toy_mean_acc", "elemental_mean_acc"], rows)


def lm_eval_table():
    """Side-by-side raw vs sft_low on the lm-eval core suite (loglikelihood) + IFEval."""
    data = {}
    for arm in ARMS:
        cands = list((GPU).glob(f"lm_eval_{arm}/**/results*.json")) if GPU.is_dir() else []
        if cands:
            data[arm] = json.loads(cands[0].read_text()).get("results", {})
    if not data:
        return "_(lm-eval-harness results not yet available)_"

    def acc(arm, task):
        m = data.get(arm, {}).get(task)
        if not m:
            return None
        return m.get("acc,none", m.get("acc_norm,none"))

    # Standard multiple-choice / loglikelihood tasks (primary metric acc).
    mc_tasks = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande",
                "openbookqa", "boolq", "sciq", "lambada_openai", "mmlu"]
    rows = []
    for t in mc_tasks:
        r, s = acc("raw", t), acc("sft_low", t)
        if r is None and s is None:
            continue
        rows.append([t, _fmt(r), _fmt(s), "chance" if t in ("mmlu", "arc_challenge") else ""])
    block = ("**lm-eval-harness core suite — accuracy** (0-shot, loglikelihood via vLLM; higher = better)\n\n"
             + md_table(["task", "raw", "sft_low", "note"], rows))

    # lambada perplexity (lower = better) if present.
    lp = {a: data.get(a, {}).get("lambada_openai", {}).get("perplexity,none") for a in ARMS}
    if any(lp.values()):
        block += (f"\n\nLAMBADA perplexity (lower better): raw {_fmt(lp.get('raw'),1)}, "
                  f"sft_low {_fmt(lp.get('sft_low'),1)}.")

    # IFEval (generative, instruction-following) if present.
    if any("ifeval" in data.get(a, {}) for a in ARMS):
        ife_keys = [("prompt_level_strict_acc,none", "prompt(strict)"),
                    ("prompt_level_loose_acc,none", "prompt(loose)"),
                    ("inst_level_strict_acc,none", "inst(strict)"),
                    ("inst_level_loose_acc,none", "inst(loose)")]
        irows = []
        for key, label in ife_keys:
            r = data.get("raw", {}).get("ifeval", {}).get(key)
            s = data.get("sft_low", {}).get("ifeval", {}).get(key)
            irows.append([label, _fmt(r), _fmt(s)])
        block += ("\n\n**IFEval — instruction following** (generative; higher = better)\n\n"
                  + md_table(["metric", "raw", "sft_low"], irows))
    return block


def _toy_prompt_map():
    from instruction_pretraining import probes
    return {p["id"]: p for p in probes.generate(seed=2026, per_family=128, demonstrations=4)}


def _elem_prompt_map():
    from instruction_pretraining import elemental
    return {p["id"]: p for p in elemental.generate(seed=2026, per_family=64, demonstrations=5)}


def _by_id(suite, key):
    d = _load(ENDPOINT / f"{suite}.json")
    if not d:
        return {}
    out = {}
    for arm in ARMS:
        res = d.get(f"{arm}:completion", {}).get("results", [])
        out[arm] = {r["id"]: r for r in res}
    return out


def toy_examples():
    """One real example per toy family: test input, gold, and each model's raw output."""
    prompts = _toy_prompt_map()
    res = _by_id("toy_greedy", "completion")
    if not res.get("raw"):
        return "_(toy examples not available)_"
    fams = {}
    for rid, r in res["raw"].items():
        fams.setdefault(r["family"], rid)
    rows = []
    for fam in sorted(fams):
        rid = fams[fam]
        pr = prompts.get(rid)
        if not pr:
            continue
        test = pr["prompt"].rsplit("Input: ", 1)[1].split("\nOutput:")[0]
        rr, sr = res["raw"].get(rid, {}), res["sft_low"].get(rid, {})
        rows.append([fam, f"`{test}`", f"`{pr['answers'][0]}`",
                     f"`{_truncate(rr.get('prediction'),40)}` {_ok(rr.get('correct'))}",
                     f"`{_truncate(sr.get('prediction'),40)}` {_ok(sr.get('correct'))}"])
    return ("**Per-family examples** (greedy; final test input, gold answer, and each model's raw output):\n\n"
            + md_table(["family", "test input", "gold", "raw output", "sft_low output"], rows))


def elemental_examples():
    prompts = _elem_prompt_map()
    res = _by_id("elemental_greedy", "completion")
    if not res.get("raw"):
        return "_(elemental examples not available)_"
    # one example per operation, plain variant
    ops = {}
    for rid, r in res["raw"].items():
        fam = r["family"]  # elemental/<op>/<variant>
        parts = fam.split("/")
        if len(parts) == 3 and parts[2] == "plain" and parts[1] not in ops:
            ops[parts[1]] = rid
    rows = []
    for op in sorted(ops):
        rid = ops[op]
        pr = prompts.get(rid)
        if not pr:
            continue
        test = pr["prompt"].rsplit("\n", 1)[1].replace(" ->", "")
        rr, sr = res["raw"].get(rid, {}), res["sft_low"].get(rid, {})
        rows.append([op, f"`{test}`", f"`{pr['answers'][0]}`",
                     f"`{_truncate(rr.get('prediction'),40)}` {_ok(rr.get('correct'))}",
                     f"`{_truncate(sr.get('prediction'),40)}` {_ok(sr.get('correct'))}"])
    return ("**Per-operation examples** (greedy, plain variant; input, gold, each model's raw output):\n\n"
            + md_table(["operation", "input", "gold", "raw output", "sft_low output"], rows))


def instruct_examples():
    """A few instruction-suite examples with each model's output (greedy + ChatML for sft_low)."""
    d = _load(ENDPOINT / "instruct_greedy.json")
    if not d:
        return "_(instruction examples not available)_"
    raw = {r["id"]: r for r in d.get("raw:completion", {}).get("results", [])}
    sft = {r["id"]: r for r in d.get("sft_low:completion", {}).get("results", [])}
    sftc = {r["id"]: r for r in d.get("sft_low:chatml", {}).get("results", [])}
    pick = ["fact-capital-fr", "fact-president", "list-fruits", "math-7x8", "antonym-hot", "trans-good-morning"]
    rows = []
    for pid in pick:
        if pid not in raw:
            continue
        prompt = raw[pid]["prompt"]
        rows.append([f"{prompt}",
                     f"`{_truncate(raw[pid]['prediction'],45)}` {_ok(raw[pid]['correct'])}",
                     f"`{_truncate(sft.get(pid,{}).get('prediction'),45)}` {_ok(sft.get(pid,{}).get('correct'))}",
                     f"`{_truncate(sftc.get(pid,{}).get('prediction'),45)}` {_ok(sftc.get(pid,{}).get('correct'))}"])
    return ("**Instruction-suite examples** (greedy; ✓/✗ = checker verdict):\n\n"
            + md_table(["prompt", "raw", "sft_low (completion)", "sft_low (ChatML)"], rows))


def build():
    sections = {
        "toy": toy_tables(), "toy_shots": toy_shots_table(),
        "elemental": elemental_tables(), "instruct": instruct_tables(),
        "perplexity": perplexity_table(), "acquisition": acquisition_table(),
        "lm_eval": lm_eval_table(),
        "toy_examples": toy_examples(), "elemental_examples": elemental_examples(),
        "instruct_examples": instruct_examples(),
    }
    return sections


def inject(report_path):
    """Regenerate the report from the marker template, filling all available tables.

    Reads docs/eval_report.template.md (has <!--SUMMARY:key--> markers), substitutes live
    tables, and writes report_path. Sections without data show a 'not yet available' note.
    """
    sections = build()
    template = ROOT / "docs" / "eval_report.template.md"
    text = (template if template.is_file() else Path(report_path)).read_text()
    for key, md in sections.items():
        text = text.replace(f"<!--SUMMARY:{key}-->", md)
    Path(report_path).write_text(text)
    return sections


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--inject":
        inject(ROOT / "docs" / "eval_report.md")
        print("Injected tables into docs/eval_report.md")
    else:
        for name, md in build().items():
            print(f"\n### {name}\n\n{md}\n")
