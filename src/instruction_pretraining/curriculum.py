"""Summarize observed skill curves; unseen acquisition remains censored."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .common import write_json


def acquisition(points, threshold):
    """First pair of consecutive measured checkpoints above threshold."""
    for index in range(len(points) - 1):
        if points[index][1] >= threshold and points[index + 1][1] >= threshold:
            return {"status": "left_censored" if index == 0 else "interval_censored",
                    "lower_tokens": None if index == 0 else points[index - 1][0],
                    "upper_tokens": points[index][0], "confirmed_at_tokens": points[index + 1][0]}
    return {"status": "right_censored", "last_observed_tokens": points[-1][0] if points else None}


def summarize(directory):
    metrics = [json.loads(p.read_text()) for p in Path(directory).glob("checkpoint-*/metrics.json")]
    metrics.sort(key=lambda m: m["tokens"])
    if not metrics:
        raise ValueError("No checkpoint evaluation metrics")
    if any(m["protocol"] != metrics[0]["protocol"] or m["identity"] != metrics[0]["identity"] for m in metrics):
        raise ValueError("Mixed evaluation protocols or training runs")
    if len({m["tokens"] for m in metrics}) != len(metrics):
        raise ValueError("Duplicate checkpoint token count")
    families = set(metrics[0]["accuracy"])
    if not families or any(set(m["accuracy"]) != families for m in metrics):
        raise ValueError("Need the same nonempty probe families at every checkpoint")
    curves = defaultdict(list)
    for metric in metrics:
        for family, accuracy in metric["accuracy"].items():
            curves[family].append((metric["tokens"], accuracy))
    return {"protocol": metrics[0]["protocol"], "identity": metrics[0]["identity"],
            "interpretation": "Observed acquisition order; no causal skill-dependency claim",
            "families": {family: {"curve": points, "acquisition": {str(t): acquisition(points, t) for t in (0.5, 0.8, 0.9)}}
                         for family, points in curves.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluations", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    write_json(args.output, summarize(args.evaluations))


if __name__ == "__main__":
    main()
