#!/usr/bin/env python3
"""Build a self-contained interactive HTML dashboard of per-task metric progression
across every training checkpoint, from a stream50b eval_out/<arm> directory.

Reads each step-<N>/ dir and extracts, per checkpoint:
  - toy ICL        : per-family accuracy (greedy + sampled)         [7 families]
  - elemental      : per-family accuracy (greedy + sampled)         [26 families]
  - toy_shots      : 0/2/4-shot overall
  - instruct       : overall acc + echo_rate (greedy + sampled)
  - lm-eval        : every task's acc / acc_norm (+ mmlu + 61 subtasks), lambada ppl
  - ifeval         : the 4 accuracy metrics
  - (perplexity)   : optional, injected from trainer_state if --trainer-state given

Emits ONE html file with Chart.js (CDN) + all series inlined as JSON, grouped into
collapsible sections with a text filter. Usage:
  python scripts/eval/build_progression_html.py \
      --eval-dir artifacts/eval/stream50b/sft_low --arm sft_low \
      --out docs/eval_progression_sft_low.html

Run STANDALONE on SageMaker Studio (no bundle needed) so you never copy the ~46GB of per-step
samples locally — scp just this file, point everything at ~/eval_out, download only the HTML:
  python build_progression_html.py \
      --arm raw=~/eval_out/raw --arm sft_low=~/eval_out/sft_low \
      --samples-dir raw=~/eval_out/raw --samples-dir sft_low=~/eval_out/sft_low \
      --out ~/dashboard.html --examples-per-task 3
(--samples-dir points at the SAME ~/eval_out/<arm> dir; per-step samples_*.jsonl live under its
step-<N>/ subdirs. toy/elemental/instruct example PROMPTS need probes_suite/instruction_suite.jsonl
beside this file — absent on Studio they show "(n/a)", but lm-eval examples are unaffected since
they come straight from the samples files. Add --example-steps 5 to read lm-eval examples only
every 5th checkpoint if the full per-checkpoint read is too slow/large — curves stay full-res.)
"""
import argparse
import glob
import json
import os
import re


TRIVIAQA_LIMIT = 1000   # first-N docs used for the triviaqa series (0 = full, inline lm-eval metric)
# Original triviaqa task stops (until: ["\n", ".", ","]) + chat/EOS markers. The harness now runs with
# NO stops (generate to max tokens), so triviaqa is re-scored OFFLINE by cutting at these.
_TQ_CUT = ("\n", ".", ",", "<|im_end|>", "<|im_start|>", "<|endoftext|>")
_DOCID_RE = re.compile(r'^\{\s*"doc_id"\s*:\s*(\d+)')


def first_resp(resp):
    while isinstance(resp, list):
        resp = resp[0] if resp else ""
    return resp if isinstance(resp, str) else str(resp)


def _tq_norm(x):
    x = re.sub(r"[^\w\s]", "", str(x).lower())
    return " ".join(x.split())


def tq_correct(s):
    """Offline triviaqa exact-match: cut the (unstopped) generation at the original task stops, then
    match (case/punctuation-insensitive) against ANY gold alias. Mirrors lm-eval's exact_match."""
    text = first_resp(s.get("resps") or s.get("filtered_resps") or "").lstrip(" ")
    cut = len(text)
    for t in _TQ_CUT:
        i = text.find(t)
        if i != -1:
            cut = min(cut, i)
    pred = _tq_norm(text[:cut])
    golds = (s.get("doc", {}).get("answer", {}) or {}).get("aliases")
    if not golds:
        t = s.get("target")
        if isinstance(t, str) and t.startswith("["):
            try:
                import ast
                t = ast.literal_eval(t)
            except Exception:
                pass
        golds = t if isinstance(t, list) else [t]
    return any(pred == _tq_norm(g) for g in golds if g is not None)


def triviaqa_subset_acc(d, fmt, limit):
    """Mean offline exact-match over docs with doc_id < limit, from the step dir's triviaqa samples
    (either layout: combined lm_eval_gen_<fmt>/ or split lm_eval_triviaqa_<fmt>/). None if absent."""
    files = []
    for sub in (f"lm_eval_triviaqa_{fmt}", f"lm_eval_gen_{fmt}"):
        files += sorted(glob.glob(os.path.join(d, sub, "**", "samples_triviaqa_*.jsonl"), recursive=True))
    if not files:
        return None
    n = k = 0
    with open(files[-1]) as fh:
        for line in fh:
            m = _DOCID_RE.match(line)
            if not m or int(m.group(1)) >= limit:
                continue
            n += 1
            k += bool(tq_correct(json.loads(line)))
    return (k / n) if n else None


def latest(pattern):
    fs = sorted(glob.glob(pattern, recursive=True))
    return fs[-1] if fs else None


def collect(eval_dir):
    steps = sorted(int(re.search(r"step-(\d+)", d).group(1))
                   for d in glob.glob(os.path.join(eval_dir, "step-*")))
    # series[group][label] = list of [step, value]
    series = {"toy_greedy": {}, "elemental_greedy": {},
              "toy_shots": {}, "instruct": {}, "lm_eval_core": {}, "mmlu_subtasks": {},
              "lm_eval_gen": {}, "ifeval": {}}

    def add(group, label, step, val):
        if val is None:
            return
        series[group].setdefault(label, []).append([step, val])

    for s in steps:
        d = os.path.join(eval_dir, f"step-{s}")
        # toy + elemental: now per-FORMAT files (toy_greedy_completion.json / _chatml.json).
        # Label each family series with its format so completion/chatml are sibling lines.
        for suite, grp in (("toy", "toy"), ("elemental", "elemental")):
            for dec in ("greedy",):
                for fmt in ("completion", "chatml"):
                    p = os.path.join(d, f"{suite}_{dec}_{fmt}.json")
                    if not os.path.exists(p):
                        continue
                    j = json.load(open(p))
                    g = f"{grp}_{dec}"
                    add(g, f"OVERALL [{fmt}]", s, j.get("overall_accuracy"))
                    for fam, v in j.get("by_family", {}).items():
                        add(g, f"{fam} [{fmt}]", s, v.get("accuracy"))
        # toy_shots: per-format
        for fmt in ("completion", "chatml"):
            p = os.path.join(d, f"toy_shots_{fmt}.json")
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            inner = j.get(list(j)[0], {}) if j else {}
            for shot, v in inner.items():
                if isinstance(v, dict) and "overall_accuracy" in v:
                    add("toy_shots", f"{shot}-shot [{fmt}]", s, v.get("overall_accuracy"))
        # instruct (greedy & sampled): one file per decode, holding every format key (arm:fmt)
        for dec in ("greedy",):
            p = os.path.join(d, f"instruct_{dec}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                for fmt_key, v in j.items():
                    tag = fmt_key.split(":")[-1]  # completion / chatml
                    add("instruct", f"acc:{tag}:{dec}", s, v.get("overall_accuracy"))
                    add("instruct", f"echo:{tag}:{dec}", s, v.get("echo_rate"))
        # lm-eval MC core + mmlu + subtasks (completion-only; prefer new dir, fall back to legacy)
        rp = latest(os.path.join(d, "lm_eval_completion", "**", "results_*.json")) \
            or latest(os.path.join(d, "lm_eval", "**", "results_*.json"))
        if rp:
            res = json.load(open(rp)).get("results", {})
            for task, m in res.items():
                acc = m.get("acc,none")
                accn = m.get("acc_norm,none")
                ppl = m.get("perplexity,none")
                grp = "mmlu_subtasks" if task.startswith("mmlu_") else "lm_eval_core"
                if acc is not None:
                    add(grp, f"{task} acc", s, acc)
                if accn is not None:
                    add(grp, f"{task} acc_norm", s, accn)
                if ppl is not None:
                    add(grp, f"{task} ppl", s, ppl)
        # generative lm-eval (gsm8k/triviaqa) — both formats
        for fmt in ("completion", "chatml"):
            gp = latest(os.path.join(d, f"lm_eval_gen_{fmt}", "**", "results_*.json"))
            tq = triviaqa_subset_acc(d, fmt, TRIVIAQA_LIMIT) if TRIVIAQA_LIMIT else None
            if tq is not None:   # fixed first-N-doc subset, offline-rescored (same docs for every arm)
                add("lm_eval_gen", f"triviaqa [{fmt}]", s, tq)
            if gp:
                for task, m in json.load(open(gp)).get("results", {}).items():
                    if task == "triviaqa" and tq is not None:
                        continue
                    val = m.get("exact_match,none") or m.get("exact_match,flexible-extract") \
                        or m.get("acc,none")
                    if val is not None:
                        add("lm_eval_gen", f"{task} [{fmt}]", s, val)
        # ifeval — per format if present, else the legacy single dir (label it completion)
        for fmt, subdir in (("completion", f"lm_eval_ifeval_completion"),
                            ("chatml", f"lm_eval_ifeval_chatml"),
                            ("completion", "lm_eval_ifeval")):
            ip = latest(os.path.join(d, subdir, "**", "results_*.json"))
            if not ip:
                continue
            m = json.load(open(ip)).get("results", {}).get("ifeval", {})
            for metric in ("prompt_level_strict_acc,none", "prompt_level_loose_acc,none",
                           "inst_level_strict_acc,none", "inst_level_loose_acc,none"):
                if m.get(metric) is not None:
                    add("ifeval", f"{metric.replace(',none','')} [{fmt}]", s, m.get(metric))
    return steps, series


def _clip(s, n=4000):
    s = str(s)
    return s if len(s) <= n else s[:n] + " …[truncated]"


def build_examples(eval_dir, steps, max_ids=40, samples_dirs=None, final_step=None,
                   lmeval_steps=None):
    """Per-example records for each task series, keyed by a STABLE id so arms join on the SAME
    prompt. toy/elemental/instruct come from eval_dir's per-step result JSONs. lm-eval
    MC/mmlu/gen/ifeval examples come from samples_*.jsonl under samples_dirs — read at EVERY
    checkpoint that has them (after a --full-sweep), so their outputs animate with the slider just
    like the gen suites. (doc_id is stable per task across checkpoints, so each step's samples join
    on the same question.) When only the final checkpoint has samples, those blocks simply show that
    one step — the JS snaps to the nearest available step either way.
    lmeval_steps, if given, restricts WHICH steps lm-eval samples are read for (a thinned subset for
    speed/size); the curves + toy/elemental examples stay full-resolution regardless.
    Returns {group: {label: {step(str): {id: {...}}}}}."""
    ex = {}
    samples_dirs = samples_dirs or []
    final_step = final_step or (steps[-1] if steps else None)

    def put(group, label, step, _id, record):
        ex.setdefault(group, {}).setdefault(label, {}).setdefault(str(step), {})[str(_id)] = record

    # deterministic probes give the exact prompt + gold for toy/elemental (seed-locked)
    probe_sets = {}
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "studio"))
        import probes_suite as P
        probe_sets = {
            "toy": {r["id"]: r for r in P.toy_generate(seed=2026, per_family=128, demonstrations=4)},
            "elemental": {r["id"]: r for r in P.elemental_generate(seed=2026, per_family=64, demonstrations=5)},
            # toy_shots: run_all_evals uses per_family=max(32, toy_per_family//2)=64 per shot count; the
            # SAME id ("<family>-<idx>") maps to a different prompt for each shot setting.
            "toy_shots": {sh: {r["id"]: r for r in P.toy_generate(seed=2026, per_family=64, demonstrations=sh)}
                          for sh in (0, 2, 4)},
        }
    except Exception as e:
        print(f"  (probe regen unavailable: {e})")

    suite_rows = {}
    sp = os.path.join(os.path.dirname(__file__), "studio", "instruction_suite.jsonl")
    if os.path.exists(sp):
        for line in open(sp):
            if line.strip():
                j = json.loads(line)
                suite_rows[j["id"]] = j

    def chatml(p):
        return f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"

    for step in steps:
        d = os.path.join(eval_dir, f"step-{step}")
        # ---- toy + elemental (keyed by probe id; labels carry [fmt] to match the chart labels) ----
        for suite in ("toy", "elemental"):
            for dec in ("greedy",):
                for fmt in ("completion", "chatml"):
                    p = os.path.join(d, f"{suite}_{dec}_{fmt}.json")
                    if not os.path.exists(p):
                        continue
                    pm = probe_sets.get(suite, {})
                    byfam = {}
                    for r in json.load(open(p)).get("results", []):
                        byfam.setdefault(r["family"], []).append(r)
                    for fam, rows in byfam.items():
                        for r in rows[:max_ids]:
                            pr = pm.get(r["id"], {})
                            base_prompt = pr.get("prompt", "(n/a)")
                            # chatml eval wraps the whole few-shot prompt as one user turn — show
                            # the EXACT string sent (with special tokens), matching the eval.
                            if fmt == "chatml" and suite == "elemental":
                                base_prompt = ("Infer the string transformation from the examples and apply it to the "
                                               "final input. Reply with only the transformed string on one line.\n\n"
                                               + base_prompt)   # harness prepends this for chatml elemental
                            sent = chatml(base_prompt) if fmt == "chatml" else base_prompt
                            put(f"{suite}_{dec}", f"{fam} [{fmt}]", step, r["id"], {
                                "prompt": _clip(sent),
                                "gold": ", ".join(pr.get("answers", [])) or "(n/a)",
                                "verifier": "first non-empty output line == gold (exact)",
                                "output": _clip(r.get("prediction", "")),
                                "extracted": r.get("extracted_answer", ""),
                                "correct": bool(r.get("correct"))})
        # ---- toy_shots: per-format file {arm: {"0"|"2"|"4": {results: [...]}}, "format": fmt} ----
        for fmt in ("completion", "chatml"):
            p = os.path.join(d, f"toy_shots_{fmt}.json")
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            inner = next((v for k, v in j.items() if k != "format" and isinstance(v, dict)), {})
            for shot, v in inner.items():
                if not (isinstance(v, dict) and "results" in v):
                    continue
                pm = probe_sets.get("toy_shots", {}).get(int(shot), {})
                byfam = {}
                for r in v["results"]:
                    byfam.setdefault(r["family"], []).append(r)
                for fam, rows in byfam.items():
                    for r in rows[:6]:       # a few per family; the id picker chooses K of these
                        pr = pm.get(r["id"], {})
                        base_prompt = pr.get("prompt", "(n/a)")
                        sent = chatml(base_prompt) if fmt == "chatml" else base_prompt
                        put("toy_shots", f"{shot}-shot [{fmt}]", step, r["id"], {
                            "prompt": _clip(sent),
                            "gold": ", ".join(pr.get("answers", [])) or "(n/a)",
                            "verifier": "first non-empty output line == gold (exact)",
                            "output": _clip(r.get("prediction", "")),
                            "extracted": r.get("extracted_answer", ""),
                            "correct": bool(r.get("correct"))})
        # ---- instruct (keyed by suite id; prompt differs by format tag, see note in JS) ----
        for dec in ("greedy",):
            p = os.path.join(d, f"instruct_{dec}.json")
            if not os.path.exists(p):
                continue
            for fmt_key, v in json.load(open(p)).items():
                tag = fmt_key.split(":")[-1]
                for r in v.get("results", [])[:max_ids]:
                    raw = r.get("prompt", "")
                    sent = chatml(raw) if tag == "chatml" else raw
                    chk = suite_rows.get(r["id"], {}).get("check", {})
                    put("instruct", f"acc:{tag}:{dec}", step, r["id"], {
                        "prompt": _clip(sent),
                        "gold": "(open-ended)",
                        "verifier": f"{chk.get('type','?')}: {chk.get('values', chk)}",
                        "output": _clip(r.get("prediction", "")),
                        "extracted": "",
                        "correct": bool(r.get("correct"))})

    # ---- lm-eval MC/mmlu/gen/ifeval: examples from samples_*.jsonl, read at EVERY checkpoint that
    # has them (after a --full-sweep). Sourced from samples_dirs (not eval_dir, which may be the lean
    # sweep w/o samples). doc_id is stable per task across checkpoints, so each step's samples join on
    # the same question; outputs then animate with the slider like the gen suites.
    def _first_resp(resp):
        if isinstance(resp, list):
            r0 = resp[0] if resp else ""
            while isinstance(r0, list):
                r0 = r0[0] if r0 else ""
            return r0
        return resp

    def read_samples(sf):
        rows = []
        with open(sf) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                if len(rows) >= max_ids:
                    break
        return rows

    def render_gen_prompt(arg0, fmt_name):
        """arg_0 is either a plain string (completion) or a 1-elem list holding a JSON
        messages array (chatml). Render chatml to the exact <|im_start|> string sent."""
        raw = arg0
        if isinstance(raw, list):
            raw = raw[0] if raw else ""
        if isinstance(raw, str) and raw.lstrip().startswith("[{"):
            try:
                msgs = json.loads(raw)
                user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                if fmt_name == "chatml":
                    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
                return user
            except Exception:
                return raw
        return raw if isinstance(raw, str) else str(raw)

    def read_lmeval_step(fdir, step, seen):
        """Read one checkpoint's samples_*.jsonl (MC/mmlu + gen + ifeval) and put() records AT that
        step. `seen` dedupes (group,label,id) WITHIN this step across multiple samples_dirs."""
        # MC/loglikelihood (lm_eval_completion, or legacy lm_eval): argmax-over-choices
        for sub in ("lm_eval_completion", "lm_eval"):
            for sf in glob.glob(os.path.join(fdir, sub, "**", "samples_*.jsonl"), recursive=True):
                mt = re.search(r"samples_(.+?)_\d{4}-\d\d-\d\dT", os.path.basename(sf))
                if not mt:
                    continue
                task = mt.group(1)
                grp = "mmlu_subtasks" if task.startswith("mmlu_") else "lm_eval_core"
                for s in read_samples(sf):
                    args = s.get("arguments", {})
                    conts = [args[k].get("arg_1", "") for k in sorted(args) if isinstance(args.get(k), dict)]
                    ctx = args.get("gen_args_0", {}).get("arg_0", "") if isinstance(args, dict) else ""
                    try:
                        lps = [float(x[0]) for x in s.get("filtered_resps", [])]
                        pick_i = max(range(len(lps)), key=lambda i: lps[i]) if lps else None
                    except Exception:
                        pick_i = None
                    try:
                        gold_i = int(s.get("target"))
                    except Exception:
                        gold_i = s.get("target")

                    def fmt(i, conts=conts):
                        return f"[{i}]{conts[i]}" if isinstance(i, int) and 0 <= i < len(conts) else str(i)
                    rec = {"prompt": _clip(ctx + "\n(choices:" + " |".join(conts) + ")"),
                           "gold": fmt(gold_i), "verifier": "argmax log-likelihood over choices == gold",
                           "output": f"picked {fmt(pick_i)}", "extracted": "", "correct": bool(s.get("acc"))}
                    for lbl in (f"{task} acc", f"{task} acc_norm"):
                        key = (grp, lbl, str(s.get("doc_id")))
                        if key not in seen:
                            seen.add(key)
                            put(grp, lbl, step, s.get("doc_id"), rec)
        # generative (gsm8k/triviaqa): both formats
        for fmt_name in ("completion", "chatml"):
            gen_files = (glob.glob(os.path.join(fdir, f"lm_eval_gen_{fmt_name}", "**", "samples_*.jsonl"), recursive=True)
                         + glob.glob(os.path.join(fdir, f"lm_eval_triviaqa_{fmt_name}", "**", "samples_*.jsonl"), recursive=True))
            for sf in gen_files:
                mt = re.search(r"samples_(.+?)_\d{4}-\d\d-\d\dT", os.path.basename(sf))
                if not mt:
                    continue
                task = mt.group(1)
                lbl = f"{task} [{fmt_name}]"
                for s in read_samples(sf):
                    args = s.get("arguments", {})
                    arg0 = args.get("gen_args_0", {}).get("arg_0", "") if isinstance(args, dict) else ""
                    prompt = render_gen_prompt(arg0, fmt_name)
                    doc = s.get("doc", {})
                    # gsm8k gold is doc["answer"] (after '####'); triviaqa gold is in doc; fall back to target
                    gold = doc.get("answer") or s.get("target") or ""
                    if isinstance(gold, str) and "####" in gold:
                        gold = gold.split("####")[-1].strip()
                    key = ("lm_eval_gen", lbl, str(s.get("doc_id")))
                    if key in seen:
                        continue
                    seen.add(key)
                    put("lm_eval_gen", lbl, step, s.get("doc_id"), {
                        "prompt": _clip(prompt), "gold": _clip(str(gold)),
                        "verifier": "exact_match of generated answer vs gold",
                        "output": _clip(_first_resp(s.get("resps") or s.get("filtered_resps") or "")),
                        "extracted": "",
                        "correct": (tq_correct(s) if (task == "triviaqa" and TRIVIAQA_LIMIT)
                                    else bool(s.get("exact_match")))})
        # ifeval: per-format dirs or legacy single dir
        for fmt_name, sub in (("completion", "lm_eval_ifeval_completion"),
                              ("chatml", "lm_eval_ifeval_chatml"),
                              ("completion", "lm_eval_ifeval")):
            for sf in glob.glob(os.path.join(fdir, sub, "**", "samples_*.jsonl"), recursive=True):
                for s in read_samples(sf):
                    args = s.get("arguments", {})
                    sent = args.get("gen_args_0", {}).get("arg_0", s.get("doc", {}).get("prompt", "")) if isinstance(args, dict) else ""
                    lbl = f"prompt_level_strict_acc [{fmt_name}]"
                    key = ("ifeval", lbl, str(s.get("doc_id")))
                    if key in seen:
                        continue
                    seen.add(key)
                    put("ifeval", lbl, step, s.get("doc_id"), {
                        "prompt": _clip(sent), "gold": "(instruction constraints)",
                        "verifier": "IFEval: output satisfies all stated constraints (strict)",
                        "output": _clip(_first_resp(s.get("resps") or s.get("filtered_resps") or "")),
                        "extracted": "", "correct": bool(s.get("prompt_level_strict_acc"))})

    # drive lm-eval reading per step (dedupe is scoped within each step). lmeval_steps optionally
    # thins the set of checkpoints we read samples for (curves/toy/elemental stay full-resolution).
    lm_steps = steps if lmeval_steps is None else [s for s in steps if s in set(lmeval_steps)]
    for step in lm_steps:
        seen = set()
        for sdir in samples_dirs:
            fdir = os.path.join(sdir, f"step-{step}")
            if os.path.isdir(fdir):
                read_lmeval_step(fdir, step, seen)


    return ex


HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>{title} — per-task progression ({nsteps} checkpoints)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
 body{{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#0d1117;color:#e6edf3}}
 header{{padding:16px 24px;border-bottom:1px solid #30363d;position:sticky;top:0;background:#0d1117;z-index:10}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#8b949e;font-size:13px}}
 #filter{{margin-top:10px;padding:7px 10px;width:320px;background:#161b22;border:1px solid #30363d;
   border-radius:6px;color:#e6edf3;font-size:13px}}
 .group{{margin:18px 24px}} .group h2{{font-size:15px;color:#58a6ff;border-bottom:1px solid #21262d;padding-bottom:6px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px}}
 .card h3{{font-size:12px;margin:2px 4px 6px;color:#c9d1d9;font-weight:600}}
 canvas{{max-height:180px}}
 .hidden{{display:none}}
 details.ex{{margin:6px 4px 0;font-size:11px}} details.ex summary{{cursor:pointer;color:#8b949e}}
 .exItem{{border-top:1px solid #21262d;padding:6px 0;white-space:pre-wrap;word-break:break-word}}
 .exItem .lbl{{color:#58a6ff;font-weight:600}} .ok{{color:#3fb950}} .no{{color:#f85149}}
 .exItem pre{{margin:2px 0;background:#0d1117;padding:5px 7px;border-radius:5px;overflow-x:auto;
   white-space:pre-wrap;word-break:break-word;font-size:10.5px;line-height:1.35}}
</style></head><body>
<header>
 <h1>{title} — per-task metric progression</h1>
 <div class="sub">{nsteps} checkpoints (step {smin}–{smax}) · {ncharts} task series · examples update with the slider · offline</div>
 <div class="sub" style="margin-top:4px">{benchmark_counts}</div>
 <input id="filter" placeholder="filter tasks… (e.g. reverse, mmlu, copy, ppl)">
 <span style="margin-left:14px">format
   <select id="fmtsel" style="background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:5px;padding:3px">
     <option value="completion">completion</option><option value="chatml">chatml</option><option value="both">both</option></select></span>
 <span style="margin-left:10px">temperature
   <select id="tempsel" style="background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:5px;padding:3px">
     <option value="0">0 (greedy)</option><option value="1">1 (sampled)</option><option value="both">both</option></select></span>
 <span style="margin-left:18px">examples @ checkpoint
   <input id="ckpt" type="range" min="0" max="{maxidx}" value="{maxidx}" step="1" style="vertical-align:middle;width:280px">
   <b id="ckptlbl" style="color:#d29922"></b></span>
</header>
<div id="root"></div>
<script>
const EXAMPLES = {examples};   // {{group: {{label: {{arm: {{step: [ex,...]}}}}}}}}
const STEPS = {steps};         // union of all arms' steps
const DATA = {data};           // {{group: {{label: {{arm: [[step,val],...]}}}}}}
const GROUP_TITLES = {titles};
const ARMS = {arms};           // ordered arm names
const ARM_COLORS = {arm_colors};
const root = document.getElementById('root');
// Arms named *_t1 are the temperature-1 re-runs; everything else is temperature 0.
const tempOf = a => /_t1$/.test(a) ? 1 : 0;
const tempOk = a => {{ const v=document.getElementById('tempsel').value; return v==='both' || String(tempOf(a))===v; }};
const colOf = a => ARM_COLORS[a] || ARM_COLORS[a.replace(/_t1$/,'')] || ['#8b949e','#8b949e22'];
const charts = [];   // [{{chart, card, arms}}] for temperature toggling
let curStep = STEPS[STEPS.length-1];   // slider-selected checkpoint

function renderExamples(det, group, label){{
  // FIXED examples: one block per pre-chosen id. Prompt/gold/verifier NEVER change.
  // Only each arm's OUTPUT updates with the checkpoint slider (snap to nearest available step).
  const E=(EXAMPLES[group]||{{}})[label];
  det.querySelectorAll('.exItem,.exNone').forEach(n=>n.remove());
  if(!E||!E.ids.length){{ det.querySelector('summary').textContent='examples (none)'; return; }}
  det.querySelector('summary').textContent =
    'examples ('+E.ids.length+' fixed prompts) · outputs @ ~step '+curStep+' (slider changes outputs only)';
  const nearest=(arm)=>{{
    const byStep=E.out[arm]||{{}}; const avail=Object.keys(byStep).map(Number);
    if(!avail.length) return null;
    return avail.reduce((b,s)=>Math.abs(s-curStep)<Math.abs(b-curStep)?s:b, avail[0]);
  }};
  E.ids.forEach(id=>{{
    const m=E.meta[id]||{{}};
    const div=document.createElement('div'); div.className='exItem';
    let html='<div><span class="lbl">prompt (fixed)</span></div><pre>'+esc(m.prompt||'')+'</pre>'
      +'<div><span class="lbl">gold</span>: '+esc(m.gold||'')
      +' &nbsp; <span class="lbl">verifier</span>: '+esc(m.verifier||'')+'</div>';
    for(const arm of ARMS.filter(tempOk)){{
      const st=nearest(arm); const rec=st!=null?((E.out[arm][String(st)]||{{}})[id]):null;
      const col=colOf(arm)[0];
      if(!rec){{
        html+='<div style="margin-top:4px"><span style="color:'+col+';font-weight:700">■ '+arm+'</span> <span style="color:#6e7681">(no output)</span></div>';
      }} else {{
        const mark=rec.correct?'<span class="ok">✓</span>':'<span class="no">✗</span>';
        html+='<div style="margin-top:4px"><span style="color:'+col+';font-weight:700">■ '+arm+'</span> @ step '+st+' '+mark
          +(rec.extracted?(' <span class="lbl">extracted</span>:'+esc(rec.extracted)):'')+'</div>'
          +'<pre>'+esc(rec.output||'')+'</pre>';
      }}
    }}
    div.innerHTML=html;
    det.appendChild(div);
  }});
}}
const exPanels=[];  // [{{det,group,label}}] for slider updates
function mkCard(group, label, byArm){{
  const card=document.createElement('div'); card.className='card'; card.dataset.label=(group+' '+label).toLowerCase();
  card.dataset.group=group; card.dataset.rawlabel=label;
  const h=document.createElement('h3'); h.textContent=label; card.appendChild(h);
  const cv=document.createElement('canvas'); card.appendChild(cv);
  const isPpl=/ppl/i.test(label);
  const datasets=ARMS.filter(a=>byArm[a]&&byArm[a].length).map(a=>{{
    const c=colOf(a);
    return {{label:a, arm:a, data:byArm[a].map(p=>({{x:p[0],y:p[1]}})),
             borderColor:c[0], backgroundColor:c[1], borderWidth:1.5, pointRadius:0,
             borderDash: tempOf(a)===1 ? [5,3] : [], hidden: !tempOk(a),
             tension:0.2, fill:false}};
  }});
  card.dataset.arms=JSON.stringify(datasets.map(d=>d.arm));
  const chart=new Chart(cv,{{type:'line',data:{{datasets}},
     options:{{responsive:true,parsing:false,interaction:{{mode:'nearest',intersect:false}},
       plugins:{{legend:{{display:datasets.length>1,labels:{{color:'#c9d1d9',boxWidth:10,font:{{size:9}},
           filter:(item,data)=>!data.datasets[item.datasetIndex].hidden}}}},
         tooltip:{{callbacks:{{title:i=>'step '+(i[0]?i[0].parsed.x:'')}}}}}},
       scales:{{x:{{type:'linear',ticks:{{maxTicksLimit:6,color:'#8b949e',font:{{size:9}}}},grid:{{color:'#21262d'}}}},
         y:{{beginAtZero:!isPpl,ticks:{{color:'#8b949e',font:{{size:9}}}},grid:{{color:'#21262d'}}}}}}}}}});
  charts.push(chart);
  // examples panel (updates with the checkpoint slider)
  if((EXAMPLES[group]||{{}})[label]){{
    const det=document.createElement('details'); det.className='ex';
    const sm=document.createElement('summary'); sm.textContent='examples'; det.appendChild(sm);
    card.appendChild(det);
    renderExamples(det, group, label);
    exPanels.push({{det, group, label}});
  }}
  return card;
}}
function esc(s){{return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}
for(const group of Object.keys(DATA)){{
  const labels=Object.keys(DATA[group]); if(!labels.length) continue;
  const sec=document.createElement('div'); sec.className='group';
  // "tasks" count: distinct underlying tasks, not chart series. lm-eval/mmlu collapse
  // acc/acc_norm/ppl of the same task; others count non-OVERALL labels.
  let ntasks;
  if(group==='lm_eval_core'||group==='mmlu_subtasks'){{
    ntasks=new Set(labels.map(l=>l.replace(/ (acc_norm|acc|ppl)$/,''))).size;
  }} else {{
    ntasks=labels.filter(l=>l!=='OVERALL').length || labels.length;
  }}
  const h2=document.createElement('h2');
  h2.textContent=(GROUP_TITLES[group]||group)+' — '+ntasks+' task'+(ntasks!==1?'s':'')+' ('+labels.length+' series)';
  sec.appendChild(h2);
  const grid=document.createElement('div'); grid.className='grid';
  labels.sort().forEach(l=>grid.appendChild(mkCard(group,l,DATA[group][l])));
  sec.appendChild(grid); root.appendChild(sec);
}}
const slider=document.getElementById('ckpt'), lbl=document.getElementById('ckptlbl');
function updateStep(){{
  curStep=STEPS[+slider.value]; lbl.textContent='step '+curStep;
  exPanels.forEach(p=>{{ if(p.det.open) renderExamples(p.det, p.group, p.label); }});
}}
slider.addEventListener('input',updateStep); lbl.textContent='step '+curStep;
// re-render a panel's examples when it is first opened (lazy, keeps it snappy)
document.addEventListener('toggle', e=>{{
  if(e.target.matches('details.ex') && e.target.open){{
    const p=exPanels.find(x=>x.det===e.target); if(p) renderExamples(p.det,p.group,p.label);
  }}
}}, true);
// Format/decode parsing from group+label (3 conventions): decode is in the group name
// (toy_greedy/elemental_sampled); format is a [completion]/[chatml] suffix; instruct bakes both
// into acc:fmt:dec. MC/mmlu are decode-agnostic AND completion-only.
function fmtOf(group,label){{
  if(label.includes('[chatml]')||label.includes(':chatml:')) return 'chatml';
  if(label.includes('[completion]')||label.includes(':completion:')) return 'completion';
  return null;  // no format axis (MC/mmlu) -> always passes format filter
}}
function passesSel(group,label){{
  const fsel=document.getElementById('fmtsel').value;
  const f=fmtOf(group,label);
  if(fsel!=='both' && f!==null && f!==fsel) return false;
  return true;
}}
function applyFilters(){{
  const q=document.getElementById('filter').value.toLowerCase();
  document.querySelectorAll('.card').forEach(c=>{{
    const txtOk=!q||c.dataset.label.includes(q);
    const selOk=passesSel(c.dataset.group, c.dataset.rawlabel);
    const tempHas=JSON.parse(c.dataset.arms||'[]').some(tempOk);   // e.g. MC cards have no temp-1 arms
    c.classList.toggle('hidden', !(txtOk&&selOk&&tempHas));
  }});
  document.querySelectorAll('.group').forEach(g=>{{
    const any=[...g.querySelectorAll('.card')].some(c=>!c.classList.contains('hidden'));
    g.classList.toggle('hidden',!any);
  }});
}}
document.getElementById('filter').addEventListener('input',applyFilters);
document.getElementById('fmtsel').addEventListener('change',applyFilters);
document.getElementById('tempsel').addEventListener('change',()=>{{
  charts.forEach(ch=>{{ ch.data.datasets.forEach(d=>{{ d.hidden=!tempOk(d.arm); }}); ch.update('none'); }});
  exPanels.forEach(p=>{{ if(p.det.open) renderExamples(p.det, p.group, p.label); }});
  applyFilters();
}});
applyFilters();  // apply default (completion+greedy) on load
</script></body></html>"""

TITLES = {"toy_greedy": "Toy ICL", "elemental_greedy": "Elemental",
          "toy_shots": "Toy 0/2/4-shot slope", "instruct": "Instruction suite",
          "lm_eval_core": "lm-eval core (+mmlu rollup)", "mmlu_subtasks": "MMLU subtasks",
          "lm_eval_gen": "Generative (gsm8k/triviaqa)", "ifeval": "IFEval"}

# [line, fill] colors per arm. sft_low = blue, raw = orange; extras cycle.
ARM_COLORS = {
    "sft_low": ["#58a6ff", "#58a6ff22"],
    "raw": ["#f0883e", "#f0883e22"],
    "sft_high": ["#3fb950", "#3fb95022"],
    # size-labeled arms (e.g. a cross-size sft_low comparison) — distinct hues per size.
    "sft_low_135m": ["#58a6ff", "#58a6ff22"],   # blue
    "sft_low_360m": ["#3fb950", "#3fb95022"],   # green
    "sft_low_1p7b": ["#bc8cff", "#bc8cff22"],   # purple
    "raw_135m": ["#f0883e", "#f0883e22"],       # orange
    "raw_360m": ["#e3b341", "#e3b34122"],       # amber
    "raw_1p7b": ["#f85149", "#f8514922"],       # red
}


def main():
    ap = argparse.ArgumentParser(
        description="Per-task progression dashboard; pass one or more --arm name=dir to overlay arms.")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=DIR",
                    help="arm as name=eval_dir (repeatable, e.g. --arm sft_low=path --arm raw=path2)")
    # legacy single-arm form
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples-per-task", type=int, default=3,
                    help="how many FIXED example ids to show per task (same ids across arms & steps)")
    ap.add_argument("--samples-dir", action="append", default=[], metavar="NAME=DIR[,DIR2]",
                    help="per-arm dir(s) holding lm-eval samples_*.jsonl for examples (comma-sep for "
                         "multiple, e.g. the local full sweep + a new-tasks drop). Repeatable per arm.")
    ap.add_argument("--example-steps", type=int, default=None, metavar="EVERY_N",
                    help="only read lm-eval example samples for every Nth checkpoint (+ the final "
                         "one) to speed up/shrink the build; curves stay full-resolution. Default: "
                         "every checkpoint.")
    ap.add_argument("--triviaqa-limit", type=int, default=1000, metavar="N",
                    help="score triviaqa on the first N docs only, OFFLINE (cut the unstopped generation "
                         "at the original task stops, alias exact-match). Makes arms with the full 17,944-doc "
                         "run comparable to the N-doc runs. 0 = use lm-eval's inline full-set metric. "
                         "Default 1000.")
    ap.add_argument("--groups", default=None, metavar="G1,G2,...",
                    help="restrict the dashboard to these series groups (comma-sep). Default: all. "
                         "MC-only = 'lm_eval_core,mmlu_subtasks'. Other groups: toy_greedy,"
                         "elemental_greedy,toy_shots,instruct,lm_eval_gen,ifeval. "
                         "Use when an arm's generative data is missing/partial and you want a clean "
                         "comparison over only the groups both arms fully have.")
    args = ap.parse_args()
    global TRIVIAQA_LIMIT
    TRIVIAQA_LIMIT = max(0, args.triviaqa_limit)
    keep_groups = {g.strip() for g in args.groups.split(",") if g.strip()} if args.groups else None

    # Resolve arms -> {name: dir}. Support both --arm name=dir (new) and --eval-dir/--arm name (legacy).
    arms = {}
    for spec in args.arm:
        if "=" in spec:
            name, d = spec.split("=", 1)
            arms[name] = d
    if args.eval_dir and len(args.arm) <= 1 and not arms:
        name = args.arm[0] if args.arm else "arm"
        arms[name] = args.eval_dir
    if not arms:
        ap.error("provide at least one --arm name=dir (or legacy --eval-dir + --arm name)")

    # per-arm samples dirs for lm-eval examples
    sdirs = {}
    for spec in args.samples_dir:
        if "=" in spec:
            name, ds = spec.split("=", 1)
            sdirs[name] = [x for x in ds.split(",") if x]

    # Collect curves + id-keyed example records per arm.
    DATA, STEPS = {}, {}
    raw_ex = {}  # raw_ex[arm][group][label][step][id] = record
    for name, d in arms.items():
        steps, series = collect(d)
        STEPS[name] = steps
        for g, labels in series.items():
            if keep_groups is not None and g not in keep_groups:
                continue
            for label, pts in labels.items():
                DATA.setdefault(g, {}).setdefault(label, {})[name] = pts
        raw_ex[name] = build_examples(d, steps, max_ids=40,
                                      samples_dirs=sdirs.get(name), final_step=steps[-1],
                                      lmeval_steps=(None if args.example_steps is None else
                                                    [s for s in steps if s % args.example_steps == 0]
                                                    + [steps[-1]]))

    arm_names = list(arms)
    first = arm_names[0]
    # temp-1 re-runs are named <arm>_t1 -> same hue as the base arm (dashed line in the page).
    colors = dict(ARM_COLORS)
    for a in arm_names:
        if a not in colors:
            colors[a] = ARM_COLORS.get(re.sub(r"_t1$", "", a), ["#8b949e", "#8b949e22"])

    # Pick a FIXED set of example ids per (group,label) ONCE — from the first arm's FINAL step.
    # These ids (and their prompt/gold/verifier) never change; only each arm's OUTPUT changes
    # with the checkpoint slider. Prefer ids where arms DISAGREE at the final step (more
    # interesting), else fall back to any ids.
    K = args.examples_per_task
    # EXAMPLES[group][label] = {"ids":[...], "meta":{id:{prompt,gold,verifier}},
    #                           "out":{arm:{step:{id:{output,extracted,correct}}}}}
    EXAMPLES = {}
    for g in raw_ex[first]:
        if keep_groups is not None and g not in keep_groups:
            continue
        for label in raw_ex[first][g]:
            finalstep = STEPS[first][-1]
            final_recs = raw_ex[first][g][label].get(str(finalstep), {})
            if not final_recs:
                # fall back to the latest step that has records
                for st in reversed([str(s) for s in STEPS[first]]):
                    if raw_ex[first][g][label].get(st):
                        final_recs = raw_ex[first][g][label][st]; break
            if not final_recs:
                continue
            # ids present in ALL arms' final step (so every arm can show an output). Fall back to
            # an arm's latest step WITH records, so an arm whose final-step lm-eval samples are
            # missing still contributes to the intersection + disagreement ranking.
            def arm_final(a):
                bylabel = raw_ex.get(a, {}).get(g, {}).get(label, {})
                for st in reversed([str(s) for s in STEPS[a]]):
                    if bylabel.get(st):
                        return bylabel[st]
                return {}
            common = set(final_recs)
            for a in arm_names[1:]:
                common &= set(arm_final(a))
            common = common or set(final_recs)  # if no overlap, use first arm's ids anyway
            # rank: disagreement across arms first, then by id for determinism
            def disagrees(i):
                vals = {bool(arm_final(a).get(i, {}).get("correct")) for a in arm_names if i in arm_final(a)}
                return len(vals) > 1
            ids = sorted(common, key=lambda i: (not disagrees(i), str(i)))[:K]
            meta = {i: {k: final_recs[i][k] for k in ("prompt", "gold", "verifier")} for i in ids}
            out = {}
            for a in arm_names:
                out[a] = {}
                for st, recs in raw_ex.get(a, {}).get(g, {}).get(label, {}).items():
                    sub = {i: {k: recs[i][k] for k in ("output", "extracted", "correct")}
                           for i in ids if i in recs}
                    if sub:
                        out[a][st] = sub
            EXAMPLES.setdefault(g, {})[label] = {"ids": ids, "meta": meta, "out": out}

    all_steps = sorted({s for ss in STEPS.values() for s in ss})
    ncharts = sum(len(v) for v in DATA.values())
    nlabels = sum(len(v) for v in EXAMPLES.values())

    def task_count(group, labels):
        if group in ("lm_eval_core", "mmlu_subtasks"):
            return len({re.sub(r" (acc_norm|acc|ppl)$", "", l) for l in labels})
        n = len([l for l in labels if l != "OVERALL"])
        return n or len(labels)
    counts = {g: task_count(g, list(DATA[g])) for g in DATA if DATA[g]}
    benchmark_counts = "benchmarks: " + "  ·  ".join(
        f"{TITLES.get(g, g)}: <b>{counts[g]}</b>" for g in counts)
    arms_line = "arms: " + "  ·  ".join(
        f"<b style='color:{colors[a][0]}'>{a}</b> ({len(STEPS[a])} ckpts, "
        f"{STEPS[a][0]}–{STEPS[a][-1]})" for a in arm_names)

    html = HTML.format(
        title=" vs ".join(arm_names), nsteps=len(all_steps),
        smin=all_steps[0], smax=all_steps[-1], ncharts=ncharts,
        maxidx=len(all_steps) - 1, nex=nlabels,
        benchmark_counts=benchmark_counts + " &nbsp;|&nbsp; " + arms_line + (
            f"<br>triviaqa: first {TRIVIAQA_LIMIT} docs, offline-rescored · "
            "temp-1 arms (*_t1, dashed) are generative-only; probe/instruct results use the temperature shown in the selector (T=1 for *_t1)"
            if TRIVIAQA_LIMIT else ""),
        steps=json.dumps(all_steps), data=json.dumps(DATA), titles=json.dumps(TITLES),
        examples=json.dumps(EXAMPLES), arms=json.dumps(arm_names),
        arm_colors=json.dumps(colors))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(html)
    print(f"wrote {args.out}  (arms: {arm_names}, {ncharts} task series, "
          f"{nlabels} tasks w/ fixed examples, {os.path.getsize(args.out)//1024} KB)")


if __name__ == "__main__":
    main()
