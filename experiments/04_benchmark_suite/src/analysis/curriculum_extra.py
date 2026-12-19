"""Second-pass analysis of the learning-trajectory study, on top of src/analysis/curriculum.py.

Adds what the first pass lacks:
  1. Task-suite audit: tasks with a near-constant answer (e.g. last letter of a gerund is always
     "g") or binary answers make the paper's 50% exact-match threshold meaningless. We flag them
     and rerun the ordering statistics on a clean subset.
  2. Noise floor for ordering (H2): within-format vs cross-format Spearman rho, with a
     task-bootstrap CI of the gap.
  3. Noise floor for timing: does the per-task B-vs-A emergence shift replicate across seeds
     (correlation of shift(seed 0) with shift(seed 1)), and is it larger than the A0-vs-A1 shift?
  4. Threshold-free timing: area under the target-logp curve over log tokens.
  5. Declines that replicate in both seeds; MC declines with an item bootstrap.
  6. The SFT stage (C) per family, replicated over seeds.
  7. Scale: 135M vs 480M orderings.

Writes results/curriculum/extra.json and results/curriculum/figs/x_*.png.
"""
import gzip, json, math, os
from collections import defaultdict, Counter

import numpy as np

from src.analysis.curriculum import (load_runs, task_meta, smooth, first_cross, spearman, bucket,
                                     item_matrix, auc, SHORT, COLOR, LABEL, INK, INK2, GRID,
                                     FAMILY_ORDER, _style, _log_tokens)

RNG = np.random.default_rng(1)
A, B, C = "arm_a_pretrain", "arm_b_sft_from_scratch", "arm_c_pretrain_then_sft"


def load(root):
    runs = load_runs(root)
    for (s, arm), r in runs.items():
        if arm == C and (s, A) in runs:
            r["sft_tokens"] = r["tokens"].copy()
            r["tokens"] = r["tokens"] + runs[(s, A)]["tokens"][-1]
    return runs


# ----------------------------------------------------------------------------- 1. audit

def audit(path="data/elemental/tasks.jsonl"):
    items = defaultdict(list)
    for l in open(path, encoding="utf-8"):
        items[(r := json.loads(l))["task"]].append(r)
    out = {}
    for t, v in items.items():
        ans = Counter(x["alts"][0].strip().lower() for x in v)
        maj = ans.most_common(1)[0][1] / len(v)
        flags = []
        if maj >= 0.8: flags.append("near-constant answer")
        elif maj >= 0.4: flags.append("few answer classes")
        if len(v) < 20: flags.append(f"only {len(v)} items")
        out[t] = dict(n=len(v), n_answers=len(ans), majority_share=maj, flags=flags,
                      family=v[0]["family"], kind=v[0]["kind"])
    return out


def clean_tasks(aud):
    return {t for t, a in aud.items() if a["majority_share"] < 0.4 and a["n"] >= 20}


# ----------------------------------------------------------------------------- emergence

def levels_logp(runs, fmt):
    finals, inits = defaultdict(list), defaultdict(list)
    for (s, arm), r in runs.items():
        if arm == C: continue
        for t, v in r["res"][-1]["elemental"][fmt].items(): finals[t].append(v["logp_tok"])
        for t, v in r["res"][0]["elemental"][fmt].items(): inits[t].append(v["logp_tok"])
    lv = {}
    for t in finals:
        lo = np.mean(inits[t]); gain = max(finals[t]) - lo
        lv[t] = lo + 0.5 * gain if gain >= 0.1 else math.inf
    return lv


def emergence(runs, fmt, lv):
    out = {}
    for key, r in runs.items():
        if key[1] == C: continue
        out[key] = {t: first_cross(smooth([x["elemental"][fmt][t]["logp_tok"] for x in r["res"]]),
                                   r["tokens"], lv[t]) for t in lv}
    return out


def rho_pair(t1, t2, tasks, end):
    a = np.array([t1[t] for t in tasks]); b = np.array([t2[t] for t in tasks])
    keep = ~(np.isinf(a) & np.isinf(b))
    return spearman(bucket(a[keep], end), bucket(b[keep], end))


def ordering_noise_floor(em, tasks, end, n_boot=2000):
    """mean rho over within-format pairs and cross-format pairs, + task-bootstrap CI of gap."""
    keys = sorted(em)
    pairs = [(k1, k2) for i, k1 in enumerate(keys) for k2 in keys[i + 1:]]
    within = [p for p in pairs if p[0][1] == p[1][1]]
    cross = [p for p in pairs if p[0][1] != p[1][1]]
    tasks = sorted(tasks)

    def stat(ts):
        w = [rho_pair(em[a], em[b], ts, end) for a, b in within]
        c = [rho_pair(em[a], em[b], ts, end) for a, b in cross]
        return (np.nanmean(w) if w else np.nan), np.nanmean(c)

    w, c = stat(tasks)
    res = dict(n_tasks=len(tasks), within=w, cross=c,
               pairs={f"{SHORT[a[1]]}{a[0]}-{SHORT[b[1]]}{b[0]}": rho_pair(em[a], em[b], tasks, end)
                      for a, b in pairs})
    if within:
        gaps = []
        for _ in range(n_boot):
            ts = list(RNG.choice(tasks, size=len(tasks), replace=True))
            ww, cc = stat(ts); gaps.append(ww - cc)
        res.update(gap=w - c, gap_lo=float(np.nanpercentile(gaps, 2.5)), gap_hi=float(np.nanpercentile(gaps, 97.5)))
    return res


def shift_replication(em, tasks, end):
    """log10 shift tB/tA per seed; correlation across seeds vs pure seed noise (A0 vs A1)."""
    seeds = sorted({k[0] for k in em})
    lg = lambda v: math.log10(v if not math.isinf(v) else end * 1.5)
    tasks = [t for t in sorted(tasks) if not all(math.isinf(em[k][t]) for k in em)]
    sh = {s: np.array([lg(em[(s, B)][t]) - lg(em[(s, A)][t]) for t in tasks]) for s in seeds}
    out = dict(tasks=tasks, shift={str(s): sh[s].tolist() for s in seeds},
               median_shift={str(s): float(np.median(sh[s])) for s in seeds},
               mean_shift={str(s): float(np.mean(sh[s])) for s in seeds},
               frac_B_later={str(s): float((sh[s] > 0).mean()) for s in seeds},
               frac_B_earlier={str(s): float((sh[s] < 0).mean()) for s in seeds})
    if len(seeds) >= 2:
        s0, s1 = seeds[:2]
        out["corr_shift_across_seeds"] = spearman(sh[s0], sh[s1])
        seedA = np.array([lg(em[(s1, A)][t]) - lg(em[(s0, A)][t]) for t in tasks])
        seedB = np.array([lg(em[(s1, B)][t]) - lg(em[(s0, B)][t]) for t in tasks])
        out["mad_shift_format"] = float(np.mean(np.abs(np.concatenate([sh[s0], sh[s1]]))))
        out["mad_shift_seed"] = float(np.mean(np.abs(np.concatenate([seedA, seedB]))))
        # tasks where B is later (or earlier) by >= 0.15 decades in BOTH seeds
        both_later = [t for i, t in enumerate(tasks) if sh[s0][i] >= 0.15 and sh[s1][i] >= 0.15]
        both_earlier = [t for i, t in enumerate(tasks) if sh[s0][i] <= -0.15 and sh[s1][i] <= -0.15]
        # expected count from seed noise: same rule applied to the A-seed difference, sign-free
        out.update(both_later=both_later, both_earlier=both_earlier)
    return out


# ----------------------------------------------------------------------------- 4. AUC

def auc_table(runs, fmt, tasks, metric="logp_tok"):
    """per-task AUC over log tokens, A vs B, per seed (threshold-free timing+level)."""
    out = defaultdict(dict)
    for (s, arm), r in runs.items():
        if arm == C: continue
        for t in tasks:
            y = [x["elemental"][fmt][t][metric] for x in r["res"]]
            out[f"{SHORT[arm]}{s}"][t] = auc(y, r["tokens"])
    return out


def family_auc_gap(auct, meta, tasks, seeds):
    rows = {}
    for f in FAMILY_ORDER:
        ts = [t for t in tasks if meta[t]["family"] == f]
        if not ts: continue
        g = [np.mean([auct[f"B{s}"][t] - auct[f"A{s}"][t] for t in ts]) for s in seeds]
        rows[f] = dict(n=len(ts), gap_per_seed=[float(x) for x in g])
    return rows


# ----------------------------------------------------------------------------- 5. declines

def declines(runs, meta, fmt, metric, min_drop, tasks):
    """tasks whose smoothed curve peaks >= 3 snapshots before the end and drops >= min_drop,
    with item-bootstrap CI excluding 0; reported per run and whether all seeds of the arm agree."""
    per = {}
    for (s, arm), r in runs.items():
        if arm == C: continue
        M = item_matrix(r, fmt, metric)
        found = {}
        for t, X in M.items():
            if t not in tasks: continue
            c = smooth(X.mean(0)); k = int(np.argmax(c[1:])) + 1
            if k >= len(c) - 3 or c[k] - c[-1] < min_drop: continue
            last = X[:, -3:].mean(1)              # final = mean of last 3 snapshots
            pk = X[:, max(k - 1, 0):k + 2].mean(1)  # peak = mean of 3 around the peak
            idx = RNG.integers(0, X.shape[0], size=(2000, X.shape[0]))
            d = pk[idx].mean(1) - last[idx].mean(1)
            lo = float(np.percentile(d, 2.5))
            if lo > 0:
                found[t] = dict(peak_tokens=float(r["tokens"][k]), peak=float(pk.mean()),
                                final=float(last.mean()), drop=float(pk.mean() - last.mean()), ci_lo=lo)
        per[(s, arm)] = found
    rep = {}
    for arm in (A, B):
        ks = [k for k in per if k[1] == arm]
        common = set.intersection(*[set(per[k]) for k in ks]) if ks else set()
        rep[SHORT[arm]] = {t: {f"s{k[0]}": per[k][t] for k in ks} for t in sorted(common)}
    return {f"{SHORT[k[1]]}{k[0]}": v for k, v in per.items()}, rep


def mc_items(run, key):
    task, fmt = key.split("/")
    cols = []
    for p in run["items"]:
        d = {}
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for l in f:
                x = json.loads(l)
                if x.get("block") == "mc" and x["task"] == task and x["fmt"] == fmt:
                    d[x["i"]] = x["acc_norm"]
        cols.append(d)
    ids = sorted(cols[0])
    return np.array([[c[i] for c in cols] for i in ids], float)


def mc_analysis(runs):
    """per MC benchmark: final (mean of last 3 snapshots), peak window, early-vs-final gap with
    item bootstrap; plus A-B final gap per seed."""
    out = {}
    for (s, arm), r in runs.items():
        if arm == C: continue
        for key in r["res"][-1]["mc"]:
            X = mc_items(r, key)
            c = smooth(X.mean(0)); k = int(np.argmax(c[1:])) + 1
            last = X[:, -3:].mean(1); pk = X[:, max(k - 1, 0):k + 2].mean(1)
            idx = RNG.integers(0, X.shape[0], size=(2000, X.shape[0]))
            d = pk[idx].mean(1) - last[idx].mean(1)
            out.setdefault(key, {})[f"{SHORT[arm]}{s}"] = dict(
                n=X.shape[0], init=float(X[:, 0].mean()), final=float(last.mean()),
                peak=float(pk.mean()), peak_tokens=float(r["tokens"][k]), drop=float(pk.mean() - last.mean()),
                drop_lo=float(np.percentile(d, 2.5)), auc=auc(X.mean(0), r["tokens"]),
                last3=last.tolist() if False else None)
    return out


# ----------------------------------------------------------------------------- 6. SFT stage

def sft_stage(runs, meta, fmt, metric, tasks):
    out = {}
    for (s, arm), r in runs.items():
        if arm != C: continue
        M = item_matrix(r, fmt, metric)
        fam = defaultdict(list)
        for t, X in M.items():
            if t in tasks: fam[meta[t]["family"]].append(X[:, -1].mean() - X[:, 0].mean())
        out[f"C{s}"] = {f: dict(n=len(v), mean_delta=float(np.mean(v)), n_up=int(sum(x > 0 for x in v)))
                        for f, v in fam.items()}
        # B at its end vs C at its end, same seed
        if (s, B) in runs:
            fb = runs[(s, B)]["res"][-1]["elemental"][fmt]; fc = r["res"][-1]["elemental"][fmt]
            out[f"C{s}_minus_B{s}"] = float(np.mean([fc[t][metric] - fb[t][metric] for t in tasks]))
    return out


# ----------------------------------------------------------------------------- figures

def fig_shift(rep, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = rep["shift"]
    if len(s) < 2: return
    x, y = np.array(s["0"]), np.array(s["1"])
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.axhline(0, color=GRID, lw=1); ax.axvline(0, color=GRID, lw=1)
    j = RNG.normal(0, 0.012, size=(2, len(x)))
    ax.scatter(x + j[0], y + j[1], s=22, color=COLOR["B"], edgecolor="white", linewidth=0.8, zorder=3)
    lim = max(np.abs(x).max(), np.abs(y).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    _style(ax, "B vs A emergence shift, seed 0 (decades)", "same, seed 1 (decades)")
    ax.text(0.97, 0.03, f"Spearman r = {rep['corr_shift_across_seeds']:.2f}", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK2)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def fig_rho(nf, path):
    """dot plot: within-format vs cross-format rho, per metric & scale."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(k, v) for k, v in nf.items()]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.1))
    for i, (k, v) in enumerate(rows):
        for name, val in v["pairs"].items():
            a, b = name.split("-")
            col = COLOR["A"] if a[0] == b[0] == "A" else COLOR["B"] if a[0] == b[0] == "B" else INK2
            ax.scatter(val, i, s=26, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                       marker="o" if a[0] == b[0] else "D")
    ax.set_yticks(range(len(rows)), [k for k, _ in rows], fontsize=8)
    ax.invert_yaxis()
    _style(ax, "Spearman rho of task emergence order")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=COLOR["A"], label="A vs A (other seed)"),
         Line2D([], [], marker="o", ls="", color=COLOR["B"], label="B vs B (other seed)"),
         Line2D([], [], marker="D", ls="", color=INK2, label="A vs B")]
    ax.legend(handles=h, frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def fig_mc_grid(runs_by_scale, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in next(iter(runs_by_scale["135M"].values()))["res"][-1]["mc"] if k.endswith("/raw")]
    fig, axes = plt.subplots(2, len(keys), figsize=(2.1 * len(keys), 4.6), sharex=True, squeeze=False)
    for row, (scale, runs) in enumerate(runs_by_scale.items()):
        for ax, k in zip(axes[row], keys):
            for (s, arm), r in sorted(runs.items()):
                a = SHORT[arm]; m = r["tokens"] > 0
                ax.plot(r["tokens"][m] / 1e6, smooth([x["mc"][k]["acc_norm"] for x in r["res"]])[m],
                        color=COLOR[a], lw=1.6 if s == 0 else 1.0, alpha=1 if s == 0 else 0.55,
                        label=LABEL[a] if s == 0 else None)
            ax.set_xscale("log"); _log_tokens(ax); _style(ax)
            ax.set_title(f"{k.split('/')[0]} · {scale}", fontsize=8, color=INK, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- driver

def main():
    meta = task_meta()
    aud = audit()
    clean = clean_tasks(aud)
    R = {"135M": load("results/curriculum"), "480M": load("results/curriculum_480m")}
    os.makedirs("results/curriculum/figs", exist_ok=True)
    out = dict(audit=aud, clean_tasks=sorted(clean))
    print(f"clean tasks: {len(clean)}/{len(aud)}")

    nf_all, out["noise_floor"], out["shift"], out["auc"] = {}, {}, {}, {}
    em_store = {}
    for scale, runs in R.items():
        AB = {k: v for k, v in runs.items() if k[1] != C}
        end = max(r["tokens"][-1] for r in AB.values())
        seeds = sorted({k[0] for k in AB})
        for fmt in ("icl", "inst"):
            lv = levels_logp(runs, fmt)
            em = emergence(runs, fmt, lv)
            em_store[(scale, fmt)] = em
            learned = {t for t in lv if not math.isinf(lv[t])}
            for subset, ts in (("all", learned), ("clean", learned & clean)):
                tag = f"{scale} {fmt} {subset}"
                nf = ordering_noise_floor(em, ts, end, n_boot=500 if len(seeds) > 1 else 0)
                out["noise_floor"][tag] = nf; nf_all[tag] = nf
                sh = shift_replication(em, ts, end)
                out["shift"][tag] = sh
                print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in nf.items() if k != "pairs"},
                      "| shift median", sh["median_shift"], "corr", sh.get("corr_shift_across_seeds"),
                      "mad fmt/seed", sh.get("mad_shift_format"), sh.get("mad_shift_seed"))
                if subset == "clean" and scale == "135M":
                    fig_shift(sh, f"results/curriculum/figs/x_shift_replication_{fmt}.png",
                              f"Does B's head start/lag replicate? ({fmt} prompts)")
            auct = auc_table(runs, fmt, sorted(clean))
            out["auc"][f"{scale} {fmt}"] = family_auc_gap(auct, meta, sorted(clean), seeds)
    fig_rho({k: v for k, v in nf_all.items() if k.endswith("clean")}, "results/curriculum/figs/x_rho_noise_floor.png")

    # scale: does the ordering transfer 135M -> 480M?
    out["scale_rho"] = {}
    for fmt in ("icl", "inst"):
        e1, e2 = em_store[("135M", fmt)], em_store[("480M", fmt)]
        end = 1e9
        ts = sorted(clean & set(e1[(0, A)]))
        for arm in (A, B):
            out["scale_rho"][f"{fmt} {SHORT[arm]}"] = rho_pair(e1[(0, arm)], e2[(0, arm)], ts, end)
    print("scale rho", out["scale_rho"])

    # declines
    out["declines"] = {}
    for scale, runs in R.items():
        for fmt, metric, md in (("icl", "em", 0.10), ("icl", "logp_tok", 0.10), ("inst", "logp_tok", 0.10)):
            per, rep = declines(runs, meta, fmt, metric, md, clean)
            out["declines"][f"{scale} {fmt} {metric}"] = dict(per_run=per, replicated=rep)
            print("declines", scale, fmt, metric, {k: len(v) for k, v in per.items()},
                  "replicated", {k: list(v) for k, v in rep.items()})
    out["mc"] = {scale: mc_analysis(runs) for scale, runs in R.items()}
    out["sft"] = {scale: {f"{fmt} {m}": sft_stage(runs, meta, fmt, m, clean)
                          for fmt in ("icl", "inst") for m in ("em", "logp_tok")} for scale, runs in R.items()}
    fig_mc_grid(R, "results/curriculum/figs/x_mc_raw_both_scales.png")
    json.dump(out, open("results/curriculum/extra.json", "w"), indent=1,
              default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
    print("wrote results/curriculum/extra.json")


if __name__ == "__main__":
    main()
