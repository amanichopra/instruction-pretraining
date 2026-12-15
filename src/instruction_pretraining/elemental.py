"""Fresh string-task diagnostics inspired by ElementalTask's atomic/composite ICL probes.

Reference: https://github.com/KaiserWhoLearns/ElementalTask
Inspected revision: 82a0d57e2e2b41b34fdb2e5e58609b306f64e79b
This is a declared subset/adaptation, not the full published benchmark.
"""
import argparse
import json
from pathlib import Path
import random
import string

from .common import digest, write_json

UPSTREAM = "https://github.com/KaiserWhoLearns/ElementalTask/tree/82a0d57e2e2b41b34fdb2e5e58609b306f64e79b"
OPERATIONS = {
    "uppercase": str.upper, "lowercase": str.lower, "reverse": lambda x: x[::-1],
    "first_letter": lambda x: x[0], "last_letter": lambda x: x[-1],
}
COMPOSITIONS = {
    "upper_reverse": ("uppercase", "reverse"), "lower_reverse": ("lowercase", "reverse"),
    "upper_first": ("uppercase", "first_letter"), "lower_first": ("lowercase", "first_letter"),
    "upper_last": ("uppercase", "last_letter"), "lower_last": ("lowercase", "last_letter"),
    "reverse_first": ("reverse", "first_letter"), "reverse_last": ("reverse", "last_letter"),
}


def apply(value, operations):
    for operation in operations:
        value = OPERATIONS[operation](value)
    return value


def fresh_input(rng):
    # Non-palindromic, mixed-case strings make case changes/reversal nontrivial.
    chars = rng.sample(string.ascii_lowercase, rng.randint(4, 8))
    upper = set(rng.sample(range(len(chars)), rng.randint(1, len(chars) - 1)))
    return "".join(ch.upper() if i in upper else ch for i, ch in enumerate(chars))


def generate(seed=2026, per_family=128, demonstrations=5):
    if not 1 <= per_family <= 10000 or not 1 <= demonstrations <= 32:
        raise ValueError("Use 1..10000 tests and 1..32 demonstrations per family")
    result, used = [], set()
    tasks = {name: (name,) for name in OPERATIONS} | COMPOSITIONS
    for family, operations in tasks.items():
        rng = random.Random(int(digest([seed, "elemental", family])[:16], 16))
        examples = []
        while len(examples) < demonstrations + per_family:
            x = fresh_input(rng)
            if x.casefold() not in used:
                used.add(x.casefold())
                examples.append((x, apply(x, operations)))
        for spaced in (False, True):
            display = lambda text: " ".join(text) if spaced else text
            prefix = "\n".join(f"{display(x)} -> {display(y)}" for x, y in examples[:demonstrations])
            variant = "spaced" if spaced else "plain"
            for index, (x, y) in enumerate(examples[demonstrations:]):
                result.append({"id": f"elemental/{family}/{variant}/{index:04d}",
                               "family": f"elemental/{family}/{variant}",
                               "prompt": prefix + f"\n{display(x)} ->", "answers": [display(y)],
                               "case_sensitive": True, "operations": list(operations),
                               "task_kind": "atomic" if len(operations) == 1 else "composite",
                               "spaced": spaced, "input": x, "demonstration_inputs": [v[0] for v in examples[:demonstrations]],
                               "demonstrations": demonstrations, "generator_seed": seed, "upstream": UPSTREAM})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--per-family", type=int, default=128)
    p.add_argument("--demonstrations", type=int, default=5)
    args = p.parse_args()
    rows = generate(args.seed, args.per_family, args.demonstrations)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write_json(path.with_suffix(".manifest.json"), {"upstream": UPSTREAM, "suite": "fresh string subset adaptation",
        "atomic_tasks": 5, "composite_tasks": 8, "spacing_variants": 2, "examples": len(rows),
        "seed": args.seed, "demonstrations": args.demonstrations, "per_family": args.per_family,
        "case_sensitive": True, "probes_fingerprint": digest(rows)})


if __name__ == "__main__":
    main()
