"""Evaluate immutable checkpoints on held-out text and optional frozen skill probes."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import digest, file_hash, write_json
from .data import Corpus
def token_loss(model, inputs, labels, mask):
    """Summed held-out NLL for the explicit next-token targets from Corpus.block."""
    logits = model(input_ids=inputs, attention_mask=mask, use_cache=False).logits
    return torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum"
    )


def normalize(text, case_sensitive=False):
    value = re.sub(r"\s+", " ", text.strip())
    return value if case_sensitive else value.casefold()


def read_probes(path):
    probes = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = set()
    for row in probes:
        if not all(isinstance(row.get(key), str) and row[key] for key in ("id", "family", "prompt")):
            raise ValueError("Probes require nonempty string id, family and prompt")
        if not isinstance(row.get("answers"), list) or not row["answers"] or not all(isinstance(a, str) for a in row["answers"]):
            raise ValueError("Probes require a nonempty list of accepted answer strings")
        if row["id"] in ids:
            raise ValueError("Duplicate probe ID")
        ids.add(row["id"])
    if not probes:
        raise ValueError("Empty probe suite")
    return probes


def evaluate(args):
    corpus = Corpus(args.corpus)
    if args.max_sources < 1 or args.max_new_tokens < 1:
        raise ValueError("Evaluation limits must be positive")
    rows = sorted((r for r in corpus.rows if r["split"] == "validation"),
                  key=lambda r: digest([args.seed, r["source_id"]]))[:args.max_sources]
    if not rows:
        raise ValueError("No held-out sources")
    probes = read_probes(args.probes) if args.probes else []
    probe_hash = file_hash(args.probes) if args.probes else None
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(Path(args.checkpoints).glob("checkpoint-*"))
    checkpoints = [c for c in checkpoints if (c / "complete.json").is_file()]
    if not checkpoints:
        raise ValueError("No complete checkpoints found")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for checkpoint in checkpoints:
        target = output / checkpoint.name
        target.mkdir(exist_ok=False)  # Never silently mix two evaluation protocols.
        completion = json.loads((checkpoint / "complete.json").read_text())
        for name in ("model.safetensors", "run.json", "progress.json"):
            if file_hash(checkpoint / name) != completion["files"][name]:
                raise ValueError(f"Corrupt checkpoint: {checkpoint}/{name}")
        run = json.loads((checkpoint / "run.json").read_text())
        progress = json.loads((checkpoint / "progress.json").read_text())
        if run["identity"]["corpus"] != corpus.manifest["fingerprint"]:
            raise ValueError("Evaluation corpus differs from training corpus")
        context = run["identity"]["config"]["context_length"]
        model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        losses = defaultdict(lambda: [0.0, 0])
        predictions = []
        with torch.inference_mode(), open(target / "source_losses.jsonl", "w") as handle:
            for row in rows:
                for arm in corpus.arms:
                    # Evaluate the first unique stream prefix, without cyclic padding.
                    length = min(context, row[arm]["length"] - 1)
                    if length < 1:
                        continue
                    block = corpus.block(row, arm, 0, length)
                    inputs, labels, mask = [torch.as_tensor(x, device=device).unsqueeze(0) for x in block]
                    loss = token_loss(model, inputs, labels, mask).item()
                    losses[arm][0] += loss
                    losses[arm][1] += length
                    handle.write(json.dumps({"source_id": row["source_id"], "rendering": arm,
                                             "loss_sum": loss, "target_tokens": length}) + "\n")
            for probe in probes:
                # Prompt is supplied verbatim, with a frozen demonstration/format protocol.
                encoded = tokenizer(probe["prompt"], add_special_tokens=False, return_tensors="pt").to(device)
                if not encoded.input_ids.shape[1] or encoded.input_ids.shape[1] + args.max_new_tokens > context:
                    raise ValueError(f"Probe {probe['id']} is empty or exceeds training context; no silent truncation")
                generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                                           pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
                prediction = tokenizer.decode(generated[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)
                extracted = prediction.strip().splitlines()[0] if prediction.strip() else ""
                case_sensitive = probe.get("case_sensitive", False)
                accepted = {normalize(a, case_sensitive) for a in probe["answers"]}
                predictions.append({**probe, "prediction": prediction, "extracted_answer": extracted,
                                    "correct": normalize(extracted, case_sensitive) in accepted,
                                    "full_response_correct": normalize(prediction, case_sensitive) in accepted,
                                    "empty_output": not bool(extracted)})
        families = defaultdict(list)
        with open(target / "predictions.jsonl", "w") as handle:
            for row in predictions:
                families[row["family"]].append(row["correct"])
                handle.write(json.dumps(row) + "\n")
        write_json(target / "metrics.json", {
            "step": progress["step"], "tokens": progress["tokens"], "identity": run["identity"],
            "protocol": {"probe_sha256": probe_hash, "max_new_tokens": args.max_new_tokens,
                         "normalization": "first nonempty line, collapse whitespace, exact match; case_sensitive per probe (default false)",
                         "heldout_sources": digest([r["source_id"] for r in rows]), "max_sources": args.max_sources},
            "loss": {arm: {"nll": total / count, "perplexity": math.exp(min(700, total / count)),
                           "target_tokens": count} for arm, (total, count) in losses.items()},
            "accuracy": {family: sum(values) / len(values) for family, values in families.items()},
            "family_sizes": {family: len(values) for family, values in families.items()},
            "full_response_accuracy": {family: sum(p["full_response_correct"] for p in predictions if p["family"] == family) / len(values)
                                       for family, values in families.items()},
            "empty_outputs": sum(p["empty_output"] for p in predictions),
        })
        print(json.dumps({"evaluated": str(checkpoint), "tokens": progress["tokens"]}), flush=True)
        del model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--probes", help="Frozen JSONL: id, family, prompt, answers[]")
    p.add_argument("--max-sources", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
