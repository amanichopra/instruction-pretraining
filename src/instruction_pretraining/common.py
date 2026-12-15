"""Small, shared reproducibility and accounting helpers."""
import hashlib
import json
import math
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATASET = "fineinstructions/fineinstructions_nemotron"
DATASET_REVISION = "b1f556ec27529d09602e4dbe49de4263f5ebd068"
ARMS = ("raw", "sft", "answers")
BRACKET_ARMS = ("raw", "sft_low", "sft_high")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def checkpoint_steps(steps):
    return sorted({0, steps, *(math.ceil(steps * p / 100) for p in [1, 2, *range(5, 101, 5)])})


def split_for(group, seed, validation_fraction):
    score = int(digest([seed, group])[:16], 16) / 2**64
    return "validation" if score < validation_fraction else "train"


def learning_rate(step, steps, peak, warmup_fraction, minimum_ratio):
    warmup = max(1, math.ceil(steps * warmup_fraction))
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (minimum_ratio + (1 - minimum_ratio) * (1 + math.cos(math.pi * progress)) / 2)
