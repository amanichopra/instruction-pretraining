"""Scoring + generation helpers for LOCAL vLLM evaluation (Studio notebook).

Mirrors scripts/eval/common.py, but `complete()` talks to a locally-served vLLM
OpenAI-compatible server over HTTP (http://localhost:PORT/v1/completions) instead of a
SageMaker inference component. Every other helper (normalize/first_line/score/
repetition_metrics/chatml/CHATML_STOP, GREEDY/SAMPLED) is identical so the generation
suites score exactly as they did against the endpoint.

The probe generators come from the installed `instruction_pretraining` package if present,
otherwise from the vendored `probes_suite` in this bundle (numbers are identical — verified).
"""
import json
import re
from collections import Counter

import requests

# ---- probe suites: prefer the real package, fall back to the vendored copy ----
try:  # repo checked out in Studio (pip install -e .) -> use canonical generators
    from instruction_pretraining import probes as _probes, elemental as _elemental

    def _toy_gen(seed, per_family, demonstrations):
        return _probes.generate(seed=seed, per_family=per_family, demonstrations=demonstrations)

    def _elem_gen(seed, per_family, demonstrations):
        return _elemental.generate(seed=seed, per_family=per_family, demonstrations=demonstrations)
except Exception:  # self-contained bundle
    import probes_suite as _vendor

    def _toy_gen(seed, per_family, demonstrations):
        return _vendor.toy_generate(seed=seed, per_family=per_family, demonstrations=demonstrations)

    def _elem_gen(seed, per_family, demonstrations):
        return _vendor.elemental_generate(seed=seed, per_family=per_family, demonstrations=demonstrations)


# ---- decoding presets (identical to the endpoint harness) ----
GREEDY = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0, "seed": 0}
SAMPLED = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.3, "seed": 0}

# Module-level target of the local vLLM server; set by configure() before use.
# The vLLM OpenAI server's model id is OPTION_MODEL (the in-container mount path), which our
# docker command always sets to /opt/ml/model — that is what /v1/completions expects as `model`.
BASE_URL = "http://localhost:8081/v1"
SERVED_NAME = "/opt/ml/model"
_TIMEOUT = 120


def configure(base_url, served_name):
    """Point the completions client at a running local vLLM server."""
    global BASE_URL, SERVED_NAME
    BASE_URL = base_url.rstrip("/")
    SERVED_NAME = served_name


# ---- scoring (mirrors instruction_pretraining.evaluate.normalize, no torch dep) ----
def normalize(text, case_sensitive=False):
    value = re.sub(r"\s+", " ", text.strip())
    return value if case_sensitive else value.casefold()


def first_line(text):
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""


def score(prediction, answers, case_sensitive=False):
    """Repo protocol: extracted = first nonempty line; exact match against accepted set."""
    extracted = first_line(prediction)
    accepted = {normalize(a, case_sensitive) for a in answers}
    return {
        "prediction": prediction,
        "extracted_answer": extracted,
        "correct": normalize(extracted, case_sensitive) in accepted,
        "full_response_correct": normalize(prediction, case_sensitive) in accepted,
        "empty_output": not bool(extracted),
    }


# ---- generation via the local vLLM OpenAI /v1/completions API ----
def complete(ic, prompt, max_tokens=64, stop=None, base_url=None, served=None, **decode):
    """Generate from the local vLLM server.

    Signature matches the endpoint harness (first arg `ic` is ignored here — kept so the
    suite code is unchanged). vLLM's /v1/completions accepts `repetition_penalty`, `seed`,
    and `stop` as top-level fields and returns the identical `choices[0].text` shape.

    `base_url`/`served` override the module globals per-call — pass them when hitting
    multiple servers concurrently (parallel sweep), so there is no shared mutable state.
    """
    url = (base_url or BASE_URL).rstrip("/")
    body = {
        "model": served or SERVED_NAME,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": decode.get("temperature", 0.0),
        "top_p": decode.get("top_p", 1.0),
        "repetition_penalty": decode.get("repetition_penalty", 1.0),
    }
    if "seed" in decode:
        body["seed"] = decode["seed"]
    if stop:
        body["stop"] = stop
    resp = requests.post(f"{url}/completions", json=body, timeout=_TIMEOUT)
    resp.raise_for_status()
    out = resp.json()
    choice = out["choices"][0]
    text = choice.get("text")
    if text is None:  # chat response shape, in case messages ever used
        text = choice["message"]["content"]
    return text, out.get("usage", {})


CHATML_STOP = ["<|im_end|>", "<|im_start|>"]
# The model's REAL training EOS (tokenizer eos_token). `<|im_end|>` is only literal text in the
# ChatML template — NOT a special/EOS token — so completion-format generations must stop on
# `<|endoftext|>` to terminate the way the model was trained (raw docs end with it; see
# docs/data_preparation.md). chatml adds <|im_end|>/<|im_start|> on top to also cut the turn.
EOT_STOP = ["<|endoftext|>"]
# Convenience: chatml turn-boundary stops + the real EOS (<= 4 stops, the vLLM/OpenAI cap).
CHATML_STOP_EOT = CHATML_STOP + EOT_STOP


def chatml(user):
    """ChatML wrapper for the sft_low arm (trained on ChatML-templated data)."""
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


# ---- repetition / degeneracy metrics (identical to endpoint harness) ----
def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def repetition_metrics(text):
    """Quantify looping: distinct-n ratios, max verbatim n-gram repeat, loop flag."""
    tokens = text.split()
    metrics = {"n_tokens": len(tokens)}
    for n in (1, 2, 3):
        grams = _ngrams(tokens, n)
        metrics[f"distinct_{n}"] = (len(set(grams)) / len(grams)) if grams else 1.0
    four = _ngrams(tokens, 4)
    metrics["max_4gram_repeat"] = (max(Counter(four).values()) if four else 0)
    metrics["looping"] = bool((metrics["max_4gram_repeat"] >= 3) or
                              (len(tokens) >= 12 and metrics["distinct_2"] < 0.5))
    return metrics


# ---- probe suites (same seeds/counts as the endpoint harness) ----
def toy_probes(per_family=128, demonstrations=4, seed=2026):
    return _toy_gen(seed, per_family, demonstrations)


def elemental_probes(per_family=64, demonstrations=5, seed=2026):
    return _elem_gen(seed, per_family, demonstrations)


def toy_probes_shots(per_family, demonstrations, seed=2026):
    return _toy_gen(seed, per_family, demonstrations)
