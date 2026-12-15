"""Shared helpers for endpoint-based evaluation of the SmolLM2-135M arms.

Generation goes through the SageMaker inference components via the completions API
(always `prompt`, never chat `messages`), matching how the models are served. Scoring
reuses the repo's protocol: first nonempty output line, whitespace-collapsed, exact match,
case-sensitive per probe. Probe suites come straight from instruction_pretraining.probes
and .elemental so numbers line up with the repo's curriculum tooling.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import boto3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from instruction_pretraining import probes, elemental  # noqa: E402

AWS_REGION = "us-west-2"
PROFILE = "530615869953"
ENDPOINT = "nova-training-gemma4-e4b-sft-nextgen-ariba-v1"
ICS = {
    "raw": "nova-training-smollm2-135m-raw-v1",
    "sft_low": "nova-training-smollm2-135m-sft-low-v1",
}

# Decoding presets. Greedy is the repo's scoring protocol; sampling exposes the model
# without the greedy-looping artifact. seed fixes sampling for reproducibility.
GREEDY = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0, "seed": 0}
SAMPLED = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.3, "seed": 0}

_session = boto3.Session(region_name=AWS_REGION, profile_name=PROFILE)
_runtime = _session.client("sagemaker-runtime")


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


# ---- generation via the completions API ----
def complete(ic, prompt, max_tokens=64, stop=None, **decode):
    body = {"prompt": prompt, "max_tokens": max_tokens,
            "temperature": decode.get("temperature", 0.0),
            "top_p": decode.get("top_p", 1.0),
            "repetition_penalty": decode.get("repetition_penalty", 1.0)}
    if "seed" in decode:
        body["seed"] = decode["seed"]
    if stop:
        body["stop"] = stop
    resp = _runtime.invoke_endpoint(EndpointName=ENDPOINT, InferenceComponentName=ic,
                                    ContentType="application/json", Body=json.dumps(body).encode())
    out = json.loads(resp["Body"].read())
    choice = out["choices"][0]
    text = choice.get("text")
    if text is None:  # chat response shape, in case messages ever used
        text = choice["message"]["content"]
    return text, out.get("usage", {})


CHATML_STOP = ["<|im_end|>", "<|im_start|>"]


def chatml(user):
    """ChatML wrapper for the sft_low arm (trained on ChatML-templated data)."""
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


# ---- repetition / degeneracy metrics ----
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
    # Loop = any 4-gram repeated >=3x, or distinct-2 very low on a non-trivial output.
    metrics["looping"] = bool((metrics["max_4gram_repeat"] >= 3) or
                              (len(tokens) >= 12 and metrics["distinct_2"] < 0.5))
    return metrics


# ---- probe suites ----
def toy_probes(per_family=128, demonstrations=4, seed=2026):
    return probes.generate(seed=seed, per_family=per_family, demonstrations=demonstrations)


def elemental_probes(per_family=64, demonstrations=5, seed=2026):
    return elemental.generate(seed=seed, per_family=per_family, demonstrations=demonstrations)


def toy_probes_shots(per_family, demonstrations, seed=2026):
    """Toy probes at a chosen shot count, for the 0/2/4-shot ICL slope."""
    return probes.generate(seed=seed, per_family=per_family, demonstrations=demonstrations)
