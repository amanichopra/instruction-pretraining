"""Self-contained copy of the repo's toy + elemental ICL probe generators.

Vendored verbatim from src/instruction_pretraining/{probes,elemental}.py so the Studio
bundle needs no repo checkout. The driver imports the real package first and only falls
back to this module if the import fails — so numbers stay identical to the repo tooling.

`digest` is the only shared helper (sha256 of a JSON-canonical value) and is inlined here.
Pure stdlib: no torch, no vllm, no network.
"""
import hashlib
import json
import random
import string

# ---- shared reproducibility helper (from instruction_pretraining.common.digest) ----
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ====================== toy numeric ICL probes (probes.py) ======================
TOY_FAMILIES = ("copy", "first", "last", "reverse", "sort", "addition", "parity")
_TOY_INSTRUCTIONS = {
    "copy": "Copy the digits exactly.", "first": "Return the first digit.",
    "last": "Return the last digit.", "reverse": "Reverse the order of the digits.",
    "sort": "Sort the digits in ascending order.",
    "addition": "Add the two integers.", "parity": "Return even or odd for the integer.",
}


def _toy_instance(family, rng):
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


def toy_generate(seed=2026, per_family=128, demonstrations=4):
    if not 1 <= per_family <= 1000 or not 0 <= demonstrations <= 32:
        raise ValueError("Use 1..1000 instances/family and 0..32 demonstrations")
    result = []
    for family in TOY_FAMILIES:
        rng = random.Random(int(digest([seed, family])[:16], 16))
        seen, examples = set(), []
        while len(examples) < per_family + demonstrations:
            x, y = _toy_instance(family, rng)
            if x not in seen:
                seen.add(x)
                examples.append((x, y))
        prefix = _TOY_INSTRUCTIONS[family] + " Reply with only the answer on one line.\n\n"
        for x, y in examples[:demonstrations]:
            prefix += f"Input: {x}\nOutput: {y}\n\n"
        for index, (x, y) in enumerate(examples[demonstrations:]):
            result.append({"id": f"{family}-{index:04d}", "family": family,
                           "prompt": prefix + f"Input: {x}\nOutput:", "answers": [y],
                           "generator_seed": seed, "demonstrations": demonstrations})
    return result


# ================= elemental string-op ICL probes (elemental.py) =================
ELEMENTAL_UPSTREAM = "https://github.com/KaiserWhoLearns/ElementalTask/tree/82a0d57e2e2b41b34fdb2e5e58609b306f64e79b"
_ELEM_OPERATIONS = {
    "uppercase": str.upper, "lowercase": str.lower, "reverse": lambda x: x[::-1],
    "first_letter": lambda x: x[0], "last_letter": lambda x: x[-1],
}
_ELEM_COMPOSITIONS = {
    "upper_reverse": ("uppercase", "reverse"), "lower_reverse": ("lowercase", "reverse"),
    "upper_first": ("uppercase", "first_letter"), "lower_first": ("lowercase", "first_letter"),
    "upper_last": ("uppercase", "last_letter"), "lower_last": ("lowercase", "last_letter"),
    "reverse_first": ("reverse", "first_letter"), "reverse_last": ("reverse", "last_letter"),
}


def _elem_apply(value, operations):
    for operation in operations:
        value = _ELEM_OPERATIONS[operation](value)
    return value


def _elem_fresh_input(rng):
    # Non-palindromic, mixed-case strings make case changes/reversal nontrivial.
    chars = rng.sample(string.ascii_lowercase, rng.randint(4, 8))
    upper = set(rng.sample(range(len(chars)), rng.randint(1, len(chars) - 1)))
    return "".join(ch.upper() if i in upper else ch for i, ch in enumerate(chars))


def elemental_generate(seed=2026, per_family=128, demonstrations=5):
    if not 1 <= per_family <= 10000 or not 1 <= demonstrations <= 32:
        raise ValueError("Use 1..10000 tests and 1..32 demonstrations per family")
    result, used = [], set()
    tasks = {name: (name,) for name in _ELEM_OPERATIONS} | _ELEM_COMPOSITIONS
    for family, operations in tasks.items():
        rng = random.Random(int(digest([seed, "elemental", family])[:16], 16))
        examples = []
        while len(examples) < demonstrations + per_family:
            x = _elem_fresh_input(rng)
            if x.casefold() not in used:
                used.add(x.casefold())
                examples.append((x, _elem_apply(x, operations)))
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
                               "spaced": spaced, "input": x,
                               "demonstration_inputs": [v[0] for v in examples[:demonstrations]],
                               "demonstrations": demonstrations, "generator_seed": seed,
                               "upstream": ELEMENTAL_UPSTREAM})
    return result
