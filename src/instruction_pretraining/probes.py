"""Generate frozen, executable toy ICL diagnostics; these are not a transfer benchmark."""
import argparse
import json
from pathlib import Path
import random
from .common import digest

FAMILIES = ("copy", "first", "last", "reverse", "sort", "addition", "parity")
INSTRUCTIONS = {
    "copy": "Copy the digits exactly.", "first": "Return the first digit.",
    "last": "Return the last digit.", "reverse": "Reverse the order of the digits.",
    "sort": "Sort the digits in ascending order.",
    "addition": "Add the two integers.", "parity": "Return even or odd for the integer.",
}


def instance(family, rng):
    if family == "addition":
        a, b = rng.randrange(10, 100), rng.randrange(10, 100)
        return f"{a} + {b}", str(a + b)
    if family == "parity":
        n = rng.randrange(10000)
        return str(n), "even" if n % 2 == 0 else "odd"
    digits = "".join(str(rng.randrange(10)) for _ in range(rng.randrange(4, 9)))
    answer = {"copy": digits, "first": digits[0], "last": digits[-1],
              "reverse": digits[::-1], "sort": "".join(sorted(digits))}[family]
    return digits, answer


def generate(seed=2026, per_family=128, demonstrations=4):
    if not 1 <= per_family <= 1000 or not 0 <= demonstrations <= 32:
        raise ValueError("Use 1..1000 instances/family and 0..32 demonstrations")
    result = []
    for family in FAMILIES:
        rng = random.Random(int(digest([seed, family])[:16], 16))
        seen, examples = set(), []
        while len(examples) < per_family + demonstrations:
            x, y = instance(family, rng)
            if x not in seen:
                seen.add(x)
                examples.append((x, y))
        prefix = INSTRUCTIONS[family] + " Reply with only the answer on one line.\n\n"
        for x, y in examples[:demonstrations]:
            prefix += f"Input: {x}\nOutput: {y}\n\n"
        for index, (x, y) in enumerate(examples[demonstrations:]):
            result.append({"id": f"{family}-{index:04d}", "family": family,
                           "prompt": prefix + f"Input: {x}\nOutput:", "answers": [y],
                           "generator_seed": seed, "demonstrations": demonstrations})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--per-family", type=int, default=128)
    p.add_argument("--demonstrations", type=int, default=4)
    args = p.parse_args()
    rows = generate(args.seed, args.per_family, args.demonstrations)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
