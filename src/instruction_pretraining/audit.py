"""Inspect paired-pool size and repetition before allocating SageMaker GPUs."""
import argparse
import json
import numpy as np
import yaml
from .common import digest
from .data import Corpus, training_schedule


def audit(corpus_path, config_path):
    corpus = Corpus(corpus_path)
    with open(config_path) as handle:
        config = yaml.safe_load(handle)
    budget = config["token_budget"]
    context = config["max_seq_length"]
    rows = [r for r in corpus.rows if r["split"] == "train"]
    sampling = config.get("paired_sampling", "source_balanced")
    expected = config.get("expected_parameters")
    ratio = config.get("tokens_per_parameter", 0)
    reference = corpus.manifest.get("selection", {}).get("token_budget") if sampling == "single_pass" else budget
    if expected and ratio and reference != expected * ratio:
        raise ValueError("Corpus selection target does not match the recipe's tokens-per-parameter budget")
    arm = config.get("paired_arm", "raw")
    totals = {a: sum(r[a]["length"] for r in rows) for a in corpus.arms}
    if sampling == "single_pass" and budget == 0:
        budget = totals[arm]
    exposure = training_schedule(corpus, config["data_seed"], sampling, budget, arm).exposure(budget, context)
    report = {"corpus_fingerprint": corpus.manifest["fingerprint"], "token_budget": budget,
            "quality_filter": corpus.manifest["quality_filter"],
            "paired_sampling": sampling, "selection": corpus.manifest.get("selection"),
            "training_source_ids_sha256": digest(sorted(r["source_id"] for r in rows)),
            "near_duplicate_groups": corpus.manifest["near_duplicate_groups"],
            "source_counts": {split: sum(r["split"] == split for r in corpus.rows) for split in ("train", "validation")},
            "unique_stream_tokens": totals,
            "planned_exposure": exposure,
            "all_training_sources_will_be_seen": exposure["seen_sources"] == len(rows)}
    if sampling == "single_pass":
        report["single_pass_arms"] = {}
        for a in corpus.arms:
            ratios = np.array([r[a]["length"] / r["raw"]["length"] for r in rows])
            report["single_pass_arms"][a] = {
                "tokens": totals[a], "ratio_to_raw": totals[a] / totals["raw"],
                "per_document_ratio_min_median_max": [float(ratios.min()), float(np.median(ratios)), float(ratios.max())],
                "selected_pairs": sum(len(r.get("selected_pairs", {}).get(a, [])) for r in rows),
                "exposure": training_schedule(corpus, config["data_seed"], sampling, totals[a], a).exposure(totals[a], context)}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True)
    p.add_argument("--config", default="training/training_scripts/recipes/HuggingFaceTB--SmolLM2-135M-raw-full.yaml")
    args = p.parse_args()
    print(json.dumps(audit(args.corpus, args.config), indent=2))


if __name__ == "__main__":
    main()
