"""Analysis of the learning-trajectory study: do raw-document pretraining (A), instruction-format
pretraining (B) and pretrain->SFT (C) learn the same skills in the same order, at the same time?

Tests the Implicit Curriculum Hypothesis (Liu et al. 2026, arXiv:2604.08510) across data *formats*
built from identical documents, then goes beyond it: which tasks does each format learn earlier,
and which benchmarks get *worse* as training goes on?

Reads results/curriculum/s<seed>/<arm>/step_XXXXX.json (+ .items.jsonl.gz) from
src/evaluation/trajectory_eval.py. Writes results/curriculum/analysis.json, figs/*.png and
REPORT.md.

Emergence definitions
  paper     the paper's absolute threshold: first checkpoint where exact match, Gaussian-smoothed
            over checkpoints (sigma=1, as the paper), reaches theta (0.5 headline; 0.3 secondary).
  logp      our continuous counterpart, needed because most tasks never reach 50% exact match at
            135M params. Per task, one absolute level is shared by every arm and seed: halfway
            from the (bit-identical) random init to the best final value any arm reaches. A task
            emerges at the first checkpoint whose smoothed mean target log-prob/token crosses it.
            Shared across arms, it is an absolute threshold in the paper's sense, not the
            per-model relative threshold the paper shows is unreliable.
  Tasks that never emerge go into one bucket after the last checkpoint (paper footnote 2).
"""
import argparse, glob, gzip, json, math, os, re
from collections import defaultdict

import numpy as np

ARMS = ["arm_a_pretrain", "arm_b_sft_from_scratch", "arm_c_pretrain_then_sft"]
SHORT = {"arm_a_pretrain": "A", "arm_b_sft_from_scratch": "B", "arm_c_pretrain_then_sft": "C"}
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}   # validated categorical slots 1-3
LABEL = {"A": "A: raw documents", "B": "B: instruction format", "C": "C: A + SFT"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILY_ORDER = ["string_ops", "morphology", "translation", "world_knowledge", "arithmetic", "logic",
                "reading_comprehension", "verbal_closure", "induction", "verbal_comprehension",
                "composite_case_reversal", "composite_morphology", "composite_translation"]
RNG = np.random.default_rng(0)
MIN_LOGP_GAIN = 0.1


# ----------------------------------------------------------------------------- loading

def load_runs(root):
    """runs[(seed, arm)] = dict(steps, tokens, res=[json...], items_path=[...])."""
    runs = {}
    for d in sorted(glob.glob(f"{root}/s*/*")):
        m = re.match(r".*/s(\d+)/(arm_\w+)$", d)
        if not m or m.group(2) not in ARMS:
            continue
        files = sorted(glob.glob(f"{d}/step_*[0-9].json"))
        if not files:
            continue
        res = [json.load(open(f)) for f in files]
        runs[(int(m.group(1)), m.group(2))] = dict(
            steps=np.array([r["step"] for r in res]), tokens=np.array([r["tokens"] for r in res], float),
            res=res, items=[f[:-5] + ".items.jsonl.gz" for f in files])
    return runs


def item_matrix(run, fmt, metric):
    """{task: array [n_items, n_steps]} of a per-item elemental metric."""
    cols = []
    for p in run["items"]:
        col = defaultdict(dict)
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for l in f:
                x = json.loads(l)
                if x.get("block") != "elemental" or x["fmt"] != fmt:
                    continue
                v = x["logp"] / max(x["ntok"], 1) if metric == "logp_tok" else float(x[metric])
                col[x["task"]][x["idx"]] = v
        cols.append(col)
    out = {}
    for t in cols[0]:
        idxs = sorted(cols[0][t])
        if all(t in c and len(c[t]) == len(idxs) for c in cols):
            out[t] = np.array([[c[t][i] for c in cols] for i in idxs])
    return out


def task_meta(path="data/elemental/tasks.jsonl"):
    meta = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        meta.setdefault(r["task"], dict(family=r["family"], kind=r["kind"], prereqs=r["prereqs"]))
    return meta


# ----------------------------------------------------------------------------- core stats

def smooth(y, sigma=1.0):
    """Gaussian smoothing over checkpoint index (the paper's sigma=1), edge-renormalized."""
    y = np.asarray(y, float)
    if sigma <= 0 or y.shape[-1] < 3:
        return y
    k = np.arange(-3, 4)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    n = y.shape[-1]
    out = np.zeros_like(y)
    norm = np.zeros(n)
    for o, wi in zip(k, w):
        lo, hi = max(0, -o), min(n, n - o)
        out[..., lo:hi] += wi * y[..., lo + o:hi + o]
        norm[lo:hi] += wi
    return out / norm


def first_cross(curve, tokens, thr):
    """Token count at the first checkpoint where curve >= thr, else inf (never emerged)."""
    hit = np.nonzero((curve >= thr) & (np.asarray(tokens) > 0))[0]   # the init can't "emerge"
    return float(tokens[hit[0]]) if len(hit) else math.inf


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):      # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_perm_p(a, b, n=5000):
    obs = spearman(a, b)
    rb = np.asarray(b)
    cnt = sum(spearman(a, RNG.permutation(rb)) >= obs for _ in range(n))
    return (cnt + 1) / (n + 1)


def bucket(t, end):
    """never-emerged -> one bucket after the end of training (paper footnote 2)."""
    return np.where(np.isinf(t), end * 1.001, t)


# ----------------------------------------------------------------------------- analysis

def emergence_table(runs, meta, fmt, kind, theta=0.5, sigma=1.0):
    """{(seed, arm): {task: t*}} for kind in {'paper', 'logp'}."""
    out = {}
    levels = {}
    if kind == "logp":
        # shared per-task absolute level: halfway from init to the best final value of any run
        finals, inits = defaultdict(list), defaultdict(list)
        for (s, arm), r in runs.items():
            if arm == "arm_c_pretrain_then_sft":
                continue
            for t, v in r["res"][-1]["elemental"][fmt].items():
                finals[t].append(v["logp_tok"])
            if r["steps"][0] == 0:
                for t, v in r["res"][0]["elemental"][fmt].items():
                    inits[t].append(v["logp_tok"])
        for t in finals:
            lo = np.mean(inits[t]) if inits[t] else min(finals[t])
            gain = max(finals[t]) - lo
            # a task no run learned (< 0.1 nats/token over init) has no meaningful level
            levels[t] = lo + 0.5 * gain if gain >= MIN_LOGP_GAIN else math.inf
    for key, r in runs.items():
        if key[1] == "arm_c_pretrain_then_sft":
            continue      # C's trajectory = A's to 1B, then SFT; handled separately
        tab = {}
        for t in r["res"][-1]["elemental"][fmt]:
            metric = "em" if kind == "paper" else "logp_tok"
            y = np.array([x["elemental"][fmt][t][metric] for x in r["res"]])
            thr = theta if kind == "paper" else levels[t]
            tab[t] = first_cross(smooth(y, sigma), r["tokens"], thr)
        out[key] = tab
    return out, levels


def ordering_agreement(em_tab, end):
    """Spearman rho of emergence orderings between every pair of runs (H2)."""
    keys = sorted(em_tab)
    rows = []
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            tasks = sorted(set(em_tab[k1]) & set(em_tab[k2]))
            a = np.array([em_tab[k1][t] for t in tasks]); b = np.array([em_tab[k2][t] for t in tasks])
            keep = ~(np.isinf(a) & np.isinf(b))   # tasks neither run learned carry no order
            if keep.sum() < 5:
                continue
            a, b = bucket(a[keep], end), bucket(b[keep], end)
            rho = spearman(a, b)
            same_arm = k1[1] == k2[1]
            rows.append(dict(run1=f"{SHORT[k1[1]]}{k1[0]}", run2=f"{SHORT[k2[1]]}{k2[0]}",
                             relation="same format, other seed" if same_arm else
                             ("other format, same seed" if k1[0] == k2[0] else "other format, other seed"),
                             n_tasks=int(keep.sum()), rho=rho, p=spearman_perm_p(a, b, 2000)))
    return rows


def composite_violations(em_tab, meta):
    """H1: share of (composite, prerequisite) pairs where the composite emerged strictly first."""
    out = {}
    for key, tab in em_tab.items():
        n = v = 0
        both_never = 0
        for t, tm in meta.items():
            if tm["kind"] != "composite" or t not in tab:
                continue
            for p in tm["prereqs"]:
                if p not in tab:
                    continue
                if math.isinf(tab[t]) and math.isinf(tab[p]):
                    both_never += 1
                    continue
                n += 1
                v += tab[t] < tab[p]
        out[f"{SHORT[key[1]]}{key[0]}"] = dict(pairs=n, violations=v,
                                              rate=v / n if n else float("nan"), both_unemerged=both_never)
    return out


def bootstrap_emergence_delta(run_a, run_b, fmt, kind, levels, theta, tasks, n_boot=1000, sigma=1.0):
    """Item-bootstrap CI of t*_B - t*_A per task (same seed). Items are resampled jointly,
    since both arms answer the same items. Returns {task: dict(delta, lo, hi, p_b_first)}."""
    metric = "em" if kind == "paper" else "logp_tok"
    ma, mb = item_matrix(run_a, fmt, metric), item_matrix(run_b, fmt, metric)
    ta, tb = run_a["tokens"], run_b["tokens"]
    assert np.array_equal(ta, tb), "arms must share the snapshot grid"
    out = {}
    end = ta[-1]
    for t in tasks:
        if t not in ma or t not in mb:
            continue
        A, B = ma[t], mb[t]
        thr = theta if kind == "paper" else levels[t]
        n = A.shape[0]
        idx = RNG.integers(0, n, size=(n_boot, n))
        ca = smooth(A[idx].mean(1), sigma); cb = smooth(B[idx].mean(1), sigma)

        def fc(c):
            hit = (c >= thr) & (ta > 0)[None, :]
            first = np.where(hit.any(1), hit.argmax(1), len(ta))
            return np.append(ta, end * 1.001)[first]
        da, db = fc(ca), fc(cb)
        d = np.log10(db) - np.log10(da)   # in decades of tokens; step 0 never crosses
        point_a = first_cross(smooth(A.mean(0), sigma), ta, thr)
        point_b = first_cross(smooth(B.mean(0), sigma), ta, thr)
        out[t] = dict(t_a=point_a, t_b=point_b, log10_ratio=float(np.median(d)),
                      lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                      p_b_first=float((db < da).mean()), p_a_first=float((da < db).mean()))
    return out


def late_declines(run, fmt, metric, min_drop, n_boot=1000, sigma=1.0, tasks=None):
    """Tasks whose smoothed trajectory peaks before the end and then falls by >= min_drop.
    Significance: item bootstrap of (peak-checkpoint mean - final mean), peak chosen on the
    full-sample curve (optimistic: selection; the replication across seeds is the real test)."""
    M = item_matrix(run, fmt, metric)
    out = {}
    for t, X in M.items():
        if tasks and t not in tasks:
            continue
        c = smooth(X.mean(0), sigma)
        k = int(np.argmax(c))
        drop = c[k] - c[-1]
        if k >= len(c) - 2 or drop < min_drop:
            continue
        idx = RNG.integers(0, X.shape[0], size=(n_boot, X.shape[0]))
        diffs = X[idx][:, :, k].mean(1) - X[idx][:, :, -1].mean(1)
        out[t] = dict(peak_tokens=float(run["tokens"][k]), peak=float(c[k]), final=float(c[-1]),
                      drop=float(drop), ci_lo=float(np.percentile(diffs, 2.5)),
                      ci_hi=float(np.percentile(diffs, 97.5)))
    return out


def mc_declines(run, min_drop=0.02, sigma=1.0):
    out = {}
    keys = run["res"][-1].get("mc", {}).keys()
    for k in keys:
        y = smooth(np.array([x["mc"][k]["acc_norm"] for x in run["res"]]), sigma)
        i = int(np.argmax(y))
        if i < len(y) - 2 and y[i] - y[-1] >= min_drop:
            out[k] = dict(peak_tokens=float(run["tokens"][i]), peak=float(y[i]), final=float(y[-1]),
                          drop=float(y[i] - y[-1]))
    return out


def sft_stage_effect(run_c, fmt, metric, n_boot=2000):
    """C: per-task change from its step 0 (= A's final weights) to C's final step."""
    M = item_matrix(run_c, fmt, metric)
    out = {}
    for t, X in M.items():
        d = X[:, -1] - X[:, 0]
        idx = RNG.integers(0, len(d), size=(n_boot, len(d)))
        bs = d[idx].mean(1)
        out[t] = dict(before=float(X[:, 0].mean()), after=float(X[:, -1].mean()), delta=float(d.mean()),
                      lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return out


def auc(y, tokens):
    """Mean of a trajectory over log-spaced training time (step 0 excluded): rewards learning early."""
    m = tokens > 0
    x = np.log10(tokens[m]); yy = np.asarray(y)[m]
    return float(np.trapezoid(yy, x) / (x[-1] - x[0]))


# ----------------------------------------------------------------------------- figures

def _tok_fmt(v, _pos=None):
    """axis value in millions of tokens -> '3M' / '250M' / '1B'."""
    if v >= 1000:
        return f"{v / 1000:g}B"
    return f"{v:g}M" if v >= 1 else f"{v * 1000:g}K"


def _log_tokens(ax, which="x"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    axis.set_major_formatter(FuncFormatter(_tok_fmt))
    axis.set_minor_formatter(NullFormatter())


def _style(ax, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    if xlabel: ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)


def _family_curves(runs, meta, fmt, metric, seed):
    fam = defaultdict(dict)
    for key, r in runs.items():
        if key[0] != seed:
            continue
        tasks = r["res"][-1]["elemental"][fmt].keys()
        for f in FAMILY_ORDER:
            ts = [t for t in tasks if meta[t]["family"] == f]
            if ts:
                fam[f][SHORT[key[1]]] = (r["tokens"], np.mean(
                    [[x["elemental"][fmt][t][metric] for x in r["res"]] for t in ts], axis=0), len(ts))
    return fam


def fig_family(runs, meta, fmt, metric, seed, path, ylabel, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam = _family_curves(runs, meta, fmt, metric, seed)
    fams = [f for f in FAMILY_ORDER if f in fam]
    nc = 5; nr = math.ceil(len(fams) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(13, 2.5 * nr), sharex=True, squeeze=False)
    for ax, f in zip(axes.flat, fams):
        for arm in ("A", "B", "C"):
            if arm not in fam[f]:
                continue
            tok, y, n = fam[f][arm]
            m = tok > 0
            x = tok[m] if arm != "C" else tok[m] + 0   # C's tokens already offset
            ax.plot(x / 1e6, y[m], color=COLOR[arm], lw=2, label=LABEL[arm])
        n = next(iter(fam[f].values()))[2]
        ax.set_title(f"{f.replace('_', ' ')} (n={n})", fontsize=9, color=INK, loc="left")
        ax.set_xscale("log"); _log_tokens(ax)
        _style(ax)
    for ax in axes.flat[len(fams):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("training tokens (log)", color=INK2, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160); plt.close(fig)


def fig_val(runs, seed, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (stream, name) in zip(axes, [("pretrain_val", "raw-document held-out text"),
                                         ("sft_val", "instruction-format held-out text")]):
        for key, r in sorted(runs.items()):
            if key[0] != seed or "val" not in r["res"][-1]:
                continue
            arm = SHORT[key[1]]
            m = r["tokens"] > 0
            ax.plot(r["tokens"][m] / 1e6, [x["val"][stream]["ce"] for x, k in zip(r["res"], m) if k],
                    color=COLOR[arm], lw=2, label=LABEL[arm])
        ax.set_xscale("log"); _log_tokens(ax); ax.set_title(name, fontsize=9.5, color=INK, loc="left")
        _style(ax, "training tokens (log)", "cross-entropy (nats/token)" if ax is axes[0] else None)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def fig_mc(runs, seed, path, fmt="raw"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    some = next(r for k, r in runs.items() if k[0] == seed and "mc" in r["res"][-1])
    keys = [k for k in some["res"][-1]["mc"] if k.endswith("/" + fmt)]
    nc = 5; nr = math.ceil(len(keys) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(13, 2.5 * nr), sharex=True, squeeze=False)
    for ax, k in zip(axes.flat, keys):
        for key, r in sorted(runs.items()):
            if key[0] != seed:
                continue
            arm = SHORT[key[1]]; m = r["tokens"] > 0
            ax.plot(r["tokens"][m] / 1e6, smooth([x["mc"][k]["acc_norm"] for x in r["res"]])[m],
                    color=COLOR[arm], lw=2, label=LABEL[arm])
        ax.set_title(k.split("/")[0], fontsize=9, color=INK, loc="left"); ax.set_xscale("log"); _log_tokens(ax); _style(ax)
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (len-norm)", color=INK2, fontsize=8.5)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Zero-shot multiple choice ({fmt} prompts), smoothed", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=160); plt.close(fig)


def fig_emergence_scatter(delta, meta, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ts = [t for t in delta if not (math.isinf(delta[t]["t_a"]) and math.isinf(delta[t]["t_b"]))]
    if not ts:
        plt.close(fig); return
    end = max(max(d["t_a"], d["t_b"]) for d in delta.values() if not math.isinf(max(d["t_a"], d["t_b"])))
    never = end * 1.6
    xa = np.array([delta[t]["t_a"] if not math.isinf(delta[t]["t_a"]) else never for t in ts]) / 1e6
    xb = np.array([delta[t]["t_b"] if not math.isinf(delta[t]["t_b"]) else never for t in ts]) / 1e6
    jitter = np.exp(RNG.normal(0, 0.03, size=(2, len(ts))))
    ax.scatter(xa * jitter[0], xb * jitter[1], s=28, color=INK2, edgecolor="white", linewidth=1, zorder=3)
    lo, hi = min(xa.min(), xb.min()) / 1.5, never / 1e6 * 1.3
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--", zorder=1)
    ax.axvline(never / 1e6 / 1.25, color=GRID, lw=1); ax.axhline(never / 1e6 / 1.25, color=GRID, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    _log_tokens(ax, "x"); _log_tokens(ax, "y")
    ax.text(never / 1e6, lo * 1.15, "never", color=INK2, fontsize=7.5, ha="center", rotation=90, va="bottom")
    ax.text(lo * 1.15, never / 1e6, "never", color=INK2, fontsize=7.5, va="center")
    ax.text(lo * 1.15, hi / 1.25, "B later", color=INK2, fontsize=8, va="top")
    ax.text(hi / 1.3, lo * 1.15, "B earlier", color=INK2, fontsize=8, ha="right")
    for t in ts:   # label the most lopsided tasks
        d = delta[t]
        if abs(d["log10_ratio"]) >= 0.5 and min(d["p_a_first"], d["p_b_first"]) < 0.05:
            i = ts.index(t)
            ax.annotate(t.split(":")[-1][:22], (xa[i], xb[i]), fontsize=6.5, color=INK, xytext=(3, 3),
                        textcoords="offset points")
    _style(ax, "emergence in A: raw documents (tokens)", "emergence in B: instruction format (tokens)")
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def fig_heatmap(em_tabs, meta, end, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    keys = sorted(em_tabs, key=lambda k: (SHORT[k[1]], k[0]))
    tasks = sorted(set.intersection(*[set(em_tabs[k]) for k in keys]))
    tasks = [t for t in tasks if any(not math.isinf(em_tabs[k][t]) for k in keys)]
    if not tasks:
        return
    M = np.array([[math.log10(em_tabs[k][t]) if not math.isinf(em_tabs[k][t]) else np.nan for k in keys]
                  for t in tasks])
    cons = np.nanmean(np.where(np.isnan(M), math.log10(end) + 0.2, M), axis=1)
    order = np.argsort(cons); M = M[order]; tasks = [tasks[i] for i in order]
    cmap = LinearSegmentedColormap.from_list("seq", ["#d6e6f9", "#2a78d6", "#0c2f5c"])  # one hue
    cmap.set_bad("#f1f0ec")
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(keys), 0.17 * len(tasks) + 1.4))
    im = ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(len(keys)), [f"{SHORT[k[1]]} s{k[0]}" for k in keys], fontsize=8)
    ax.set_yticks(range(len(tasks)), [t.replace("simple_icl:", "").replace("compositional:", "comp:")[:34]
                                      for t in tasks], fontsize=6.5)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("emergence, log10 tokens (pale = never)", fontsize=7.5, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


# ----------------------------------------------------------------------------- driver

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/curriculum")
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    runs = load_runs(a.root)
    meta = task_meta()
    os.makedirs(f"{a.root}/figs", exist_ok=True)
    print("runs:", {f"{SHORT[k[1]]}{k[0]}": len(v["steps"]) for k, v in runs.items()})
    # C continues A: shift its token axis so trajectories line up
    for (s, arm), r in runs.items():
        if arm == "arm_c_pretrain_then_sft" and (s, "arm_a_pretrain") in runs:
            r["sft_tokens"] = r["tokens"].copy()
            r["tokens"] = r["tokens"] + runs[(s, "arm_a_pretrain")]["tokens"][-1]
    AB = {k: v for k, v in runs.items() if k[1] != "arm_c_pretrain_then_sft"}
    end = max(r["tokens"][-1] for r in AB.values())
    seeds = sorted({k[0] for k in runs})
    out = dict(runs={f"{SHORT[k[1]]}{k[0]}": dict(n_snapshots=len(v["steps"]),
                                                  last_tokens=float(v["tokens"][-1])) for k, v in runs.items()})

    # --- emergence under every definition / format ---
    defs = [("paper", "icl", 0.5), ("paper", "icl", 0.3), ("logp", "icl", None), ("logp", "inst", None)]
    out["emergence"] = {}
    for kind, fmt, theta in defs:
        name = f"{kind}_{fmt}" + (f"_th{theta}" if theta else "")
        tab, levels = emergence_table(AB, meta, fmt, kind, theta or 0.5)
        n_emerged = {f"{SHORT[k[1]]}{k[0]}": int(sum(not math.isinf(v) for v in t.values()))
                     for k, t in tab.items()}
        out["emergence"][name] = dict(
            n_emerged=n_emerged,
            agreement=ordering_agreement(tab, end),
            composite_violations=composite_violations(tab, meta),
            per_run={f"{SHORT[k[1]]}{k[0]}": t for k, t in tab.items()},
            levels=levels)
        # A vs B, same seed: who learns each task first
        deltas = {}
        for s in seeds:
            ka, kb = (s, "arm_a_pretrain"), (s, "arm_b_sft_from_scratch")
            if ka in runs and kb in runs:
                deltas[s] = bootstrap_emergence_delta(runs[ka], runs[kb], fmt, kind, levels,
                                                      theta or 0.5, sorted(tab[ka]), a.n_boot)
        out["emergence"][name]["delta_B_vs_A"] = {str(s): d for s, d in deltas.items()}
        if deltas and 0 in deltas:
            fig_emergence_scatter(deltas[0], meta, f"{a.root}/figs/emergence_scatter_{name}.png",
                                  f"Task emergence, A vs B ({name}, seed 0)")
        fig_heatmap(tab, meta, end, f"{a.root}/figs/emergence_heatmap_{name}.png",
                    f"Emergence order ({name})")
        print(f"[{name}] emerged per run: {n_emerged}")

    # --- family-level summaries: AUC over log time, final values ---
    fam_summary = {}
    for (s, arm), r in runs.items():
        if arm == "arm_c_pretrain_then_sft":
            continue
        for fmt in ("icl", "inst"):
            for metric in ("em", "em_cs", "logp_tok"):
                for f in FAMILY_ORDER:
                    ts = [t for t in r["res"][-1]["elemental"][fmt] if meta[t]["family"] == f]
                    if not ts:
                        continue
                    y = np.mean([[x["elemental"][fmt][t][metric] for x in r["res"]] for t in ts], axis=0)
                    fam_summary.setdefault(f"{SHORT[arm]}{s}", {}).setdefault(fmt, {}).setdefault(metric, {})[f] = \
                        dict(final=float(y[-1]), auc_logtime=auc(y, r["tokens"]), n_tasks=len(ts))
    out["family_summary"] = fam_summary

    # --- what gets worse during training ---
    out["late_declines"] = {}
    for (s, arm), r in AB.items():
        tag = f"{SHORT[arm]}{s}"
        out["late_declines"][tag] = dict(
            em_icl=late_declines(r, "icl", "em", 0.10),
            logp_icl=late_declines(r, "icl", "logp_tok", 0.15),
            logp_inst=late_declines(r, "inst", "logp_tok", 0.15),
            mc=mc_declines(r))
    # --- SFT stage (C) ---
    out["sft_stage"] = {}
    for (s, arm), r in runs.items():
        if arm == "arm_c_pretrain_then_sft":
            out["sft_stage"][f"C{s}"] = {f"{fmt}_{m}": sft_stage_effect(r, fmt, m)
                                        for fmt in ("icl", "inst") for m in ("em", "logp_tok")}
    # --- MC and val trajectories (raw numbers for the report) ---
    out["mc"] = {f"{SHORT[k[1]]}{k[0]}": dict(tokens=r["tokens"].tolist(), **{
        kk: [x["mc"][kk]["acc_norm"] for x in r["res"]] for kk in r["res"][-1].get("mc", {})})
        for k, r in runs.items()}
    out["val"] = {f"{SHORT[k[1]]}{k[0]}": dict(tokens=r["tokens"].tolist(), **{
        n: [x["val"][n]["ce"] for x in r["res"]] for n in r["res"][-1].get("val", {})})
        for k, r in runs.items()}

    for s in seeds:
        fig_val(runs, s, f"{a.root}/figs/val_ce_s{s}.png")
        fig_mc(runs, s, f"{a.root}/figs/mc_raw_s{s}.png", "raw")
        fig_mc(runs, s, f"{a.root}/figs/mc_instruction_s{s}.png", "instruction")
        for fmt, metric, yl, ttl in [("icl", "em", "exact match", "Paper task suite, exact match (paper prompts)"),
                                     ("icl", "logp_tok", "target log-prob / token", "Paper task suite, target log-prob (paper prompts)"),
                                     ("inst", "logp_tok", "target log-prob / token", "Paper task suite, target log-prob (instruction template)")]:
            fig_family(runs, meta, fmt, metric, s, f"{a.root}/figs/family_{fmt}_{metric}_s{s}.png", yl,
                       ttl + f", seed {s}")

    json.dump(out, open(f"{a.root}/analysis.json", "w"), indent=1,
              default=lambda o: None if isinstance(o, float) and math.isinf(o) else o)
    print(f"wrote {a.root}/analysis.json and figs/")


if __name__ == "__main__":
    main()
