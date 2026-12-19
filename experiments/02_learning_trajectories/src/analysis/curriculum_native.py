"""Re-analysis of the 135M learning-trajectory study (arms A = raw, B = sft_low) with each model
scored in its own training format, plus the original same-prompt pairing as a check.

Pairings (prompt format per arm):
  native : raw (A) <- the paper's plain prompt ("icl"); sft_low (B) <- the same prompt wrapped in
           its training template "Instruction: {prompt}\n\nAnswer:" ("inst").
  plain  : both get the paper's plain prompt (what slides 13-14 showed before).
  inst   : both get the instruction template.

Task set: the 83 clean tasks of curriculum_extra.py minus the two induction tasks whose prompts are
broken in the paper's own released data (Letter Sets: empty question on every item; Locations:
ASCII art with leftover <br> tags), and minus two single broken items (an empty gold answer in
translate_eng_fr_upper_reverse; a raw-LaTeX query in RL4). Per-task curves are rebuilt from the
per-item files so the dropped items are excluded.

Emergence definitions:
  logp      ours: shared per-task level, halfway from the init to the best final value of any run
            in the pairing; first checkpoint where the smoothed (sigma=1) mean log-prob/token of the
            gold answer crosses it.
  em50      the paper's absolute threshold: smoothed exact match >= 0.5.
  rel50     the paper's relative threshold: smoothed exact match >= 0.5 x the run's own maximum
            (tasks with max exact match 0 never emerge).
  Never-emerged tasks are binned after the last checkpoint (paper footnote 2).

Writes results/curriculum/native_format/summary.json and REPORT.md. CPU only.
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.analysis.curriculum import (load_runs, task_meta, smooth, first_cross, spearman, bucket,
                                     item_matrix, auc, FAMILY_ORDER)

A, B = "arm_a_pretrain", "arm_b_sft_from_scratch"
NAME = {A: "raw", B: "sft_low"}
PAIRINGS = {"native": {A: "icl", B: "inst"}, "plain": {A: "icl", B: "icl"}, "inst": {A: "inst", B: "inst"}}
BROKEN_TASKS = {"textfrct:I1_Letter_Sets_Test", "textfrct:I2_Locations_Test"}
RNG = np.random.default_rng(7)
OUT = "results/curriculum/native_format"


def broken_items():
    """(task, idx) of single items with an empty gold answer or a raw-LaTeX query."""
    bad = set()
    for l in open("data/elemental/tasks.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if not r["target"].strip() or not any(a.strip() for a in r["alts"]):
            bad.add((r["task"], r["idx"]))
        if r["task"].startswith("textfrct:RL4") and "\\" in r["prompt"]:
            bad.add((r["task"], r["idx"]))
    return bad


def curves(runs, tasks, bad):
    """cur[(seed, arm, fmt, metric)][task] = per-checkpoint mean over the kept items."""
    cur = {}
    for (s, arm), r in runs.items():
        if arm not in (A, B):
            continue
        for fmt in ("icl", "inst"):
            for metric in ("logp_tok", "em"):
                m = item_matrix(r, fmt, metric)
                d = {}
                for t in tasks:
                    X = m[t]
                    keep = [k for k in range(X.shape[0]) if (t, k) not in bad]   # idx is 0..n-1
                    d[t] = X[keep].mean(0)
                cur[(s, arm, fmt, metric)] = d
    return cur


def emergence(cur, runs, pairing, tasks, kind):
    fmt = PAIRINGS[pairing]
    keys = [(s, arm) for (s, arm) in runs if arm in (A, B)]
    em = {}
    if kind == "logp":
        lv = {}
        for t in tasks:
            inits = [cur[(s, arm, fmt[arm], "logp_tok")][t][0] for s, arm in keys]
            finals = [cur[(s, arm, fmt[arm], "logp_tok")][t][-1] for s, arm in keys]
            lo = float(np.mean(inits)); gain = max(finals) - lo
            lv[t] = lo + 0.5 * gain if gain >= 0.1 else math.inf
        for s, arm in keys:
            em[(s, arm)] = {t: first_cross(smooth(cur[(s, arm, fmt[arm], "logp_tok")][t]), runs[(s, arm)]["tokens"], lv[t])
                            for t in tasks}
    else:
        for s, arm in keys:
            tab = {}
            for t in tasks:
                y = smooth(cur[(s, arm, fmt[arm], "em")][t])
                if kind == "em50":
                    thr = 0.5
                else:   # rel50
                    thr = 0.5 * y[1:].max() if y[1:].max() > 0 else math.inf
                tab[t] = first_cross(y, runs[(s, arm)]["tokens"], thr)
            em[(s, arm)] = tab
    return em


def rho(t1, t2, tasks, end):
    a = np.array([t1[t] for t in tasks]); b = np.array([t2[t] for t in tasks])
    keep = ~(np.isinf(a) & np.isinf(b))
    if keep.sum() < 5:
        return float("nan"), int(keep.sum())
    return spearman(bucket(a[keep], end), bucket(b[keep], end)), int(keep.sum())


def ordering(em, tasks, end, n_boot=2000):
    keys = sorted(em)
    pairs = [(k1, k2) for i, k1 in enumerate(keys) for k2 in keys[i + 1:]]
    within = [p for p in pairs if p[0][1] == p[1][1]]
    cross = [p for p in pairs if p[0][1] != p[1][1]]
    tasks = sorted(tasks)

    def stat(ts):
        w = [rho(em[a], em[b], ts, end)[0] for a, b in within]
        c = [rho(em[a], em[b], ts, end)[0] for a, b in cross]
        return np.nanmean(w), np.nanmean(c)

    w, c = stat(tasks)
    gaps = []
    for _ in range(n_boot):
        ts = list(RNG.choice(tasks, size=len(tasks), replace=True))
        ww, cc = stat(ts); gaps.append(ww - cc)
    per = {f"{NAME[a[1]]}{a[0]}-{NAME[b[1]]}{b[0]}": dict(zip(("rho", "n"), rho(em[a], em[b], tasks, end)))
           for a, b in pairs}
    return dict(within=float(w), cross=float(c), gap=float(w - c),
                gap_lo=float(np.nanpercentile(gaps, 2.5)), gap_hi=float(np.nanpercentile(gaps, 97.5)),
                n_ordered=int(np.mean([v["n"] for v in per.values()])), pairs=per,
                within_by_arm={NAME[arm]: float(np.nanmean([rho(em[a], em[b], tasks, end)[0]
                                                            for a, b in within if a[1] == arm]))
                               for arm in (A, B)})


def violations(em, meta, tasks, n_perm=2000):
    """H1. Paper definition: share of (composite, prerequisite, model) triples with
    t*(prereq) > t*(composite); never-emerged = binned at the end, so two never-emerged tasks tie
    (no violation). Also reported over the triples where at least one of the two emerged, with a
    permutation baseline (emergence times shuffled across tasks within each run)."""
    tset = set(tasks)
    pairs = [(c, p) for c, m in meta.items() if m["kind"] == "composite" and c in tset
             for p in m["prereqs"] if p in tset]

    def count(tabs):
        allv = n_all = v_inf = n_inf = 0
        for tab in tabs:
            for c, p in pairs:
                n_all += 1
                viol = tab[p] > tab[c]
                allv += viol
                if not (math.isinf(tab[c]) and math.isinf(tab[p])):
                    n_inf += 1; v_inf += viol
        return allv, n_all, v_inf, n_inf

    tabs = list(em.values())
    allv, n_all, v_inf, n_inf = count(tabs)
    base = []
    for _ in range(n_perm):
        sh = []
        for tab in tabs:
            vals = [tab[t] for t in tasks]
            perm = RNG.permutation(len(vals))
            sh.append({t: vals[perm[i]] for i, t in enumerate(tasks)})
        a, n, vi, ni = count(sh)
        base.append(vi / ni if ni else np.nan)
    per_run = {}
    for k, tab in em.items():
        a, n, vi, ni = count([tab])
        per_run[f"{NAME[k[1]]}{k[0]}"] = dict(violations=vi, pairs=ni)
    return dict(paper_rate=allv / n_all, paper_n=n_all, rate=v_inf / n_inf if n_inf else float("nan"),
                n=n_inf, violations=v_inf, chance=float(np.nanmean(base)), per_run=per_run)


def lag(em, tasks, end):
    seeds = sorted({k[0] for k in em})
    lg = lambda v: math.log10(v if not math.isinf(v) else end * 1.5)
    ts = [t for t in sorted(tasks) if not all(math.isinf(em[k][t]) for k in em)]
    out = dict(n_tasks=len(ts))
    sh = {}
    for s in seeds:
        d = np.array([lg(em[(s, B)][t]) - lg(em[(s, A)][t]) for t in ts])
        both_emerged = np.array([not math.isinf(em[(s, B)][t]) and not math.isinf(em[(s, A)][t]) for t in ts])
        sh[s] = d
        out[str(s)] = dict(later=float((d > 0).mean()), earlier=float((d < 0).mean()), tie=float((d == 0).mean()),
                           factor_mean=float(10 ** d[both_emerged].mean()) if both_emerged.any() else float("nan"),
                           factor_median=float(10 ** np.median(d[both_emerged])) if both_emerged.any() else float("nan"),
                           n_both_emerged=int(both_emerged.sum()))
    if len(seeds) >= 2:
        out["shift_corr_across_seeds"] = spearman(sh[seeds[0]], sh[seeds[1]])
        out["earlier_in_both_seeds"] = [t for i, t in enumerate(ts) if sh[seeds[0]][i] < 0 and sh[seeds[1]][i] < 0]
        out["later_in_both_seeds"] = int(sum(sh[seeds[0]][i] > 0 and sh[seeds[1]][i] > 0 for i in range(len(ts))))
    return out


def family_auc(cur, runs, pairing, tasks, meta):
    """raw AUC - sft_low AUC of mean log-prob/token over log tokens (> 0 = sft_low behind)."""
    fmt = PAIRINGS[pairing]
    seeds = sorted({s for (s, arm) in runs if arm in (A, B)})
    rows = {}
    for f in FAMILY_ORDER:
        ts = [t for t in tasks if meta[t]["family"] == f]
        if not ts:
            continue
        g = []
        for s in seeds:
            tok = runs[(s, A)]["tokens"]
            g.append(float(np.mean([auc(cur[(s, A, fmt[A], "logp_tok")][t], tok) -
                                    auc(cur[(s, B, fmt[B], "logp_tok")][t], tok) for t in ts])))
        rows[f] = dict(n=len(ts), gap_per_seed=g)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {k: v for k, v in load_runs("results/curriculum").items() if k[1] in (A, B)}
    meta = task_meta()
    clean = set(json.load(open("results/curriculum/extra.json"))["clean_tasks"])
    tasks = sorted(clean - BROKEN_TASKS)
    bad = broken_items()
    print(f"{len(tasks)} tasks ({len(clean)} clean - {len(clean & BROKEN_TASKS)} broken); "
          f"dropped items: {sorted(b for b in bad if b[0] in set(tasks))}")
    end = max(r["tokens"][-1] for r in runs.values())
    cur = curves(runs, tasks, bad)
    out = dict(tasks=tasks, n_tasks=len(tasks), dropped_tasks=sorted(BROKEN_TASKS),
               dropped_items=sorted(list(b) for b in bad if b[0] in set(tasks)), results={})
    for pairing in PAIRINGS:
        res = {}
        for kind in ("logp", "em50", "rel50"):
            em = emergence(cur, runs, pairing, tasks, kind)
            n_emerged = {f"{NAME[k[1]]}{k[0]}": int(sum(not math.isinf(v) for v in tab.values())) for k, tab in em.items()}
            r = dict(n_emerged=n_emerged)
            try:
                r["ordering"] = ordering(em, tasks, end)
            except Exception as e:   # too few emerged tasks to rank
                r["ordering"] = dict(error=str(e))
            r["h1"] = violations(em, meta, tasks)
            r["lag"] = lag(em, tasks, end)
            res[kind] = r
            o = r["ordering"]
            print(f"[{pairing:6s} {kind:5s}] emerged {n_emerged} | rho within {o.get('within', float('nan')):.3f} "
                  f"cross {o.get('cross', float('nan')):.3f} gap {o.get('gap', float('nan')):.3f} "
                  f"[{o.get('gap_lo', float('nan')):.3f},{o.get('gap_hi', float('nan')):.3f}] | "
                  f"H1 {r['h1']['violations']}/{r['h1']['n']}={r['h1']['rate']:.2f} (chance {r['h1']['chance']:.2f}, "
                  f"paper-def {r['h1']['paper_rate']:.2f}) | later {[round(r['lag'][str(s)]['later'], 2) for s in (0, 1)]} "
                  f"earlier {[round(r['lag'][str(s)]['earlier'], 2) for s in (0, 1)]} "
                  f"factor {[round(r['lag'][str(s)]['factor_mean'], 2) for s in (0, 1)]}")
        res["family_auc"] = family_auc(cur, runs, pairing, tasks, meta)
        out["results"][pairing] = res
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    for p in PAIRINGS:
        print(p, {f: [round(x, 2) for x in v["gap_per_seed"]] for f, v in out["results"][p]["family_auc"].items()})


if __name__ == "__main__":
    main()
