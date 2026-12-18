"""Figures for the paper, from the saved result files (no new experiments).

  python make_figures.py      -> figs/*.pdf
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = os.path.expanduser("~/Documents/pretrain_from_scratch")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})

# ---------------------------------------------------------------- fig 1: B - A on exp04 benchmarks
cmp_ = json.load(open(os.path.join(PROJ, "results/exp04_existing/compare.json")))
NAMES = {"winogrande": "WinoGrande", "piqa": "PIQA", "hellaswag": "HellaSwag", "arc_easy": "ARC-Easy",
         "arc_challenge": "ARC-Challenge", "boolq": "BoolQ", "siqa": "SIQA", "openbookqa": "OpenBookQA",
         "mmlu": "MMLU", "sciq": "SciQ", "csqa": "CommonsenseQA", "blimp": "BLiMP"}
keep = [("ll", "winogrande", 0), ("ll", "piqa", 0), ("ll", "hellaswag", 0), ("ll", "arc_easy", 5),
        ("ll", "arc_challenge", 5), ("ll", "boolq", 5), ("ll", "siqa", 5), ("ll", "openbookqa", 5),
        ("ll", "mmlu", 5), ("ll", "sciq", 0), ("ll", "csqa", 0), ("blimp", "blimp", 0),
        ("gen", "boolq", 5), ("gen", "siqa", 5), ("gen", "arc_easy", 5), ("gen", "mmlu", 5)]
rows = []
for fam, t, k in keep:
    o = next(o for o in cmp_ if (o["family"], o["task"], o["shots"]) == (fam, t, k))
    lab = ("gen. " if fam == "gen" else "") + NAMES[t] + (f" ({k}-shot)" if fam != "blimp" else "")
    rows.append((lab, o["diff"] * 100, o["lo"] * 100, o["hi"] * 100))
fig, ax = plt.subplots(figsize=(3.25, 3.3))
ys = list(range(len(rows)))[::-1]
for y, (lab, d, lo, hi) in zip(ys, rows):
    sig = lo > 0 or hi < 0
    ax.plot([lo, hi], [y, y], color=BLUE if sig else TXT2, lw=2, solid_capstyle="round")
    ax.plot(d, y, "o", ms=4.5, color=BLUE if sig else "white", mec=BLUE if sig else TXT2, mew=1.2, zorder=3)
ax.axvline(0, color=TXT2, lw=0.8)
ax.axhline(3.5, color=GRID, lw=0.8)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("SFT PT − Raw-Text PT (points)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_exp04_forest.pdf")); plt.close(fig)

# ---------------------------------------------------------------- fig 2: curriculum
S = json.load(open(os.path.join(PROJ, "results/curriculum/native_format/summary.json")))["results"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.75, 2.4), gridspec_kw={"width_ratios": [1, 2.1]})
conds = [("plain", "same prompt"), ("native", "own format")]
w = 0.36
for i, (c, lab) in enumerate(conds):
    o = S[c]["logp"]["ordering"]
    a1.bar(i - w / 2 - 0.01, o["within"], w, color=BLUE, label="within format (seed vs seed)" if i == 0 else None)
    a1.bar(i + w / 2 + 0.01, o["cross"], w, color=ORANGE, label="across formats (Raw-Text vs SFT PT)" if i == 0 else None)
    a1.text(i - w / 2 - 0.01, o["within"] + 0.01, f"{o['within']:.2f}", ha="center", va="bottom", color=TXT, fontsize=7)
    a1.text(i + w / 2 + 0.01, o["cross"] + 0.01, f"{o['cross']:.2f}", ha="center", va="bottom", color=TXT, fontsize=7)
a1.set_xticks([0, 1]); a1.set_xticklabels([c[1] for c in conds]); a1.set_ylim(0, 1.4); a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a1.set_ylabel("Spearman ρ of emergence order")
a1.legend(frameon=False, fontsize=6.5, loc="upper left")
a1.set_title("(a)", loc="left", fontsize=8)
fam = S["plain"]["family_auc"]
FN = {"string_ops": "string ops", "morphology": "morphology", "translation": "translation",
      "world_knowledge": "world knowl.", "arithmetic": "arithmetic", "logic": "logic",
      "reading_comprehension": "reading comp.", "verbal_closure": "verbal closure",
      "verbal_comprehension": "verbal comp.", "composite_case_reversal": "comp: case/rev.",
      "composite_morphology": "comp: morph.", "composite_translation": "comp: transl."}
order = sorted(fam, key=lambda k: -sum(fam[k]["gap_per_seed"]) / 2)
x = list(range(len(order)))
a2.bar([i - 0.2 for i in x], [fam[k]["gap_per_seed"][0] for k in order], 0.38, color=BLUE, label="seed 0")
a2.bar([i + 0.2 for i in x], [fam[k]["gap_per_seed"][1] for k in order], 0.38, color=ORANGE, label="seed 1")
a2.axhline(0, color=TXT2, lw=0.8)
a2.set_xticks(x); a2.set_xticklabels([FN[k] for k in order], rotation=40, ha="right", fontsize=6.5)
a2.set_ylabel("AUC gap, Raw-Text − SFT PT")
a2.legend(frameon=False, fontsize=6.5, loc="upper right")
a2.grid(axis="y", color=GRID, lw=0.6); a2.set_axisbelow(True)
a2.set_title("(b)", loc="left", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_curriculum.pdf")); plt.close(fig)
print("wrote", os.listdir(OUT))
