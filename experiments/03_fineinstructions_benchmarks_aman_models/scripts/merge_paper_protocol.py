"""Build results_paper_protocol/: raw prompted with Instruction:/Answer: (the paper's template for
models pretrained on raw text, §4.3) and sft_low prompted with ChatML, its own training format.
sft_low's generations and judge verdicts are copied from results/ (same prompts, same answers)."""
import json, os
SRC, DST = "results", "results_paper_protocol"
for bench in ["mixeval", "mtbench101", "alpacaeval"]:
    new = json.load(open(f"{DST}/generations_{bench}.json"))
    old = json.load(open(f"{SRC}/generations_{bench}.json"))
    assert [it["instruction"] for it in new["items"]] == [it["instruction"] for it in old["items"]]
    assert list(new["models"]) == ["raw"] or set(new["models"]) == {"raw", "sft_low"}
    new["models"]["sft_low"] = old["models"]["sft_low"]
    new["template"] = {"raw": "instruction", "sft_low": "chatml"}
    json.dump(new, open(f"{DST}/generations_{bench}.json", "w"), indent=1)
    if bench != "alpacaeval":
        cache = f"{DST}/judge_cache_{bench}.jsonl"
        have = set()
        if os.path.exists(cache):
            have = {json.loads(l)["custom_id"] for l in open(cache)}
        with open(cache, "a") as out:
            n = 0
            for line in open(f"{SRC}/judge_cache_{bench}.jsonl"):
                r = json.loads(line)
                if r["custom_id"].split("|")[1] == "sft_low" and r["custom_id"] not in have:
                    out.write(line); n += 1
        print(bench, "copied", n, "sft_low verdicts")
print("merged")
