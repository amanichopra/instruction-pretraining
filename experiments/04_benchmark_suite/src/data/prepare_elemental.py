"""Build the elemental/compositional task suite of Liu et al. (2026), "What Do Language Models
Learn and When? The Implicit Curriculum Hypothesis" (arXiv:2604.08510), as one frozen JSONL.

Source: the authors' repo (github.com/KaiserWhoLearns/ElementalTask, cloned to
data/elemental_src/ElementalTask). The repo is used as *data only*; none of its code is run.

Prompts are taken verbatim from the authors' own per-item eval logs for Pythia-6.9B step 77000
(`results/pythia_6.9b/pythia-6.9b_step77000/*_detailed.jsonl`), the most complete snapshot in the
repo (107 task files). Each record there holds the exact prompt and target the authors scored.
Freezing them means every one of our checkpoints sees byte-identical prompts.

Three tasks from the paper's tables are missing from that snapshot. They are rebuilt with the
authors' own prompt builders and data:
  * simple_icl:last_letter, simple_icl:translate_eng_sp: SimpleICLTask.build_prompt (5 fixed
    category demos, minus any demo equal to the query) over dataset/simple.csv. Our
    reimplementation reproduces the snapshot's first_letter/translate_eng_fr prompts
    byte-for-byte (190/190, 173/173), so the rebuild is faithful.
  * compositional:translate_eng_sp_{upper,lower,reverse,first,last,upper_reverse}:
    CompositionalTask.build_prompt (5 demos sampled from the same category, query excluded)
    over dataset/compositional.csv. The authors sample unseeded; we use a fixed seed.

Tasks dropped, with reasons:
  * textfrct duplicates without the factor code (e.g. "Vocabulary_Test_I" duplicates
    "V1_Vocabulary_Test_I"): the coded copy is kept.
  * textfrct MA2/MA3 (associative memory): the logged prompts omit the list to be memorized
    ("Task: Objest-Number Test\\nQuestion: post\\nAnswer:"), so they can't be solved.
  * textfrct Controlled_Association / Opposites: not in the paper's task tables; targets are
    long ';;'-joined lists that the exact-match rule can never hit.

Other normalizations:
  * ioi_task: target is the indirect object (first element of the logged list); 1000 items are
    subsampled to 200 (fixed seed) to keep per-checkpoint cost bounded.
  * ';;'-joined targets (textfrct CV1/CV2/CV3) are kept as alternatives; scoring accepts any.

Output rows: {task, family, category, kind: elemental|composite, prereqs: [task...],
              prompt, target, alts: [str...], idx}
"""
import argparse, ast, csv, glob, json, os, random, re

SRC = "data/elemental_src/ElementalTask"
SNAP = f"{SRC}/results/pythia_6.9b/pythia-6.9b_step77000"
PREFIX = "EleutherAI_pythia-6.9b_step77000_"

SIMPLE_DEMOS = {  # verbatim from tasks/implementations/simple_icl_task.py
    "last_letter": [
        "the cat went up the tree -> e", "elephants are cool -> l",
        "beautiful morning sunshine -> e", "running through the forest -> t",
        "amazing journey ahead -> d"],
    "translate_eng_sp": [
        "hello -> hola", "goodbye -> adiós", "thank you -> gracias", "please -> por favor",
        "yes -> sí", "cat -> gato", "dog -> perro", "house -> casa", "car -> coche",
        "book -> libro", "flower -> flor", "pen -> bolígrafo", "pencil -> lápiz", "flower -> flor"],
}

# composite op token -> elemental prerequisite task
OP_TO_TASK = {
    "gerund": "simple_icl:present_to_gerund", "plural": "simple_icl:singular_to_plural",
    "upper": "simple_icl:uppercase", "lower": "simple_icl:lowercase",
    "first": "simple_icl:first_letter", "last": "simple_icl:last_letter",
    "reverse": "token_reversal",
}

DROP = {"textfrct:MA2_Objest-Number_Test", "textfrct:MA3_First_And_Last_Name_Test",
        "textfrct:Objest-Number_Test", "textfrct:First_And_Last_Name_Test",
        "textfrct:Controlled_Association_Test", "textfrct:Opposites_Test"}

# paper's category grouping (Appendix E figures)
FRCT_FAMILY = {"CV": "verbal_closure", "I": "induction", "V": "verbal_comprehension",
               "RG": "arithmetic", "RL": "logic", "MA": "associative_memory"}


def composite_prereqs(cat):
    """'translate_eng_fr_upper_reverse' -> [translate_eng_fr, uppercase, token_reversal]."""
    pre = []
    m = re.match(r"translate_(eng|fr|sp)_(eng|fr|sp)_?(.*)$", cat)
    if m:
        pre.append(f"simple_icl:translate_{m.group(1)}_{m.group(2)}")
        rest = m.group(3)
    else:
        rest = cat
    for op in [x for x in rest.split("_") if x]:
        pre.append(OP_TO_TASK[op])
    return pre


def family_of(task, cat):
    if task.startswith("compositional:"):
        return "composite_translation" if cat.startswith("translate") else (
            "composite_morphology" if cat.split("_")[0] in ("gerund", "plural") else "composite_case_reversal")
    if task.startswith("textfrct:"):
        code = re.match(r"([A-Z]+)\d", cat).group(1)
        return FRCT_FAMILY.get(code, "frct_other")
    if task.startswith("simple_icl:"):
        c = cat
        if c in ("uppercase", "lowercase", "first_letter", "last_letter"): return "string_ops"
        if c in ("present_to_gerund", "singular_to_plural"): return "morphology"
        if c.startswith("translate"): return "translation"
        return "world_knowledge"
    return {"copying": "string_ops", "token_reversal": "string_ops", "string_analogy": "string_ops",
            "basic_arithmetic": "arithmetic", "math": "arithmetic",
            "multistep_arithmetic": "arithmetic", "logical_ops": "logic",
            "fact_extraction": "reading_comprehension", "coreference": "reading_comprehension",
            "ignoring_context": "reading_comprehension", "ioi_task": "reading_comprehension",
            "part_of_speech": "reading_comprehension"}[task.split(":")[0]]


def canonical_name(fname):
    t = os.path.basename(fname)[len(PREFIX):-len("_detailed.jsonl")]
    if t.startswith("compositional_"):
        body = t[len("compositional_"):]
        half = body[: (len(body) - 1) // 2]   # names are "<cat>_<cat>"
        assert body == f"{half}_{half}", t
        return f"compositional:{half}", half
    if t.startswith("simple_icl_"):
        c = t[len("simple_icl_"):]
        return f"simple_icl:{c}", c
    if t.startswith("textfrct_"):
        c = t[len("textfrct_"):]
        return f"textfrct:{c}", c
    for fam in ("multistep_arithmetic", "logical_ops", "fact_extraction", "coreference"):
        if t.startswith(fam + "_"):
            c = t[len(fam) + 1:]
            return f"{fam}:{c}", c
    return t, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/elemental/tasks.jsonl")
    p.add_argument("--ioi-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rows = []

    for f in sorted(glob.glob(f"{SNAP}/{PREFIX}*_detailed.jsonl")):
        task, cat = canonical_name(f)
        if task in DROP:
            continue
        if task.startswith("textfrct:") and not re.match(r"[A-Z]+\d_", cat):
            continue  # uncoded duplicate of a coded textfrct task
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        if task == "ioi_task":
            recs = rng.sample(recs, a.ioi_n)
        for i, r in enumerate(recs):
            tgt = str(r["target"])
            if task == "ioi_task":
                tgt = ast.literal_eval(tgt)[0]  # "['Phil', 'Henry']" -> "Phil"
            rows.append(dict(task=task, category=cat, prompt=r["prompt"], target=tgt, idx=i))

    # --- rebuilt: missing simple ICL tasks ---
    simple = list(csv.DictReader(open(f"{SRC}/dataset/simple.csv", encoding="utf-8")))
    for cat, demos in SIMPLE_DEMOS.items():
        q = [x for x in simple if x["category_name"] == cat]
        if not q and cat == "translate_eng_sp":   # backfill from sp->eng, as the authors do
            q = [dict(question=x["answer"], answer=x["question"])
                 for x in simple if x["category_name"] == "translate_sp_eng"]
        for i, x in enumerate(q):
            ds = [d for d in demos if d.split("->", 1)[0].strip() != x["question"]][:5]
            prompt = "".join(d + "\n" for d in ds) + f"{x['question']} ->"
            rows.append(dict(task=f"simple_icl:{cat}", category=cat, prompt=prompt,
                             target=x["answer"], idx=i, rebuilt=True))

    # --- rebuilt: missing translate_eng_sp composites ---
    comp = list(csv.DictReader(open(f"{SRC}/dataset/compositional.csv", encoding="utf-8")))
    have = {r["task"] for r in rows}
    for cat in sorted({x["category_name"] for x in comp}):
        task = f"compositional:{cat}"
        if task in have or not cat.startswith("translate_eng_sp"):
            continue
        q = [x for x in comp if x["category_name"] == cat]
        for i, x in enumerate(q):
            pool = [d for d in q if d["input"] != x["input"]]
            demos = rng.sample(pool, 5)
            prompt = "\n".join(f"{d['input']} -> {d['output']}" for d in demos) + f"\n{x['input']} ->"
            rows.append(dict(task=task, category=cat, prompt=prompt, target=x["output"],
                             idx=i, rebuilt=True))

    for r in rows:
        r["kind"] = "composite" if r["task"].startswith("compositional:") else "elemental"
        r["prereqs"] = composite_prereqs(r["category"]) if r["kind"] == "composite" else []
        r["family"] = family_of(r["task"], r["category"])
        r["alts"] = [t.strip() for t in r["target"].split(";;")] if ";;" in r["target"] else [r["target"]]

    tasks = sorted({r["task"] for r in rows})
    missing_pre = {p for r in rows for p in r["prereqs"]} - set(tasks)
    assert not missing_pre, f"prerequisites with no task: {missing_pre}"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_el = len({r['task'] for r in rows if r['kind'] == 'elemental'})
    print(f"wrote {len(rows)} items, {len(tasks)} tasks ({n_el} elemental, "
          f"{len(tasks) - n_el} composite) -> {a.out}")


if __name__ == "__main__":
    main()
