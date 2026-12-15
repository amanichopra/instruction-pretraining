#!/usr/bin/env python3
"""Run ALL SmolLM2 evals (135M or 1.7B) in a SageMaker Studio notebook, incrementally.

For one model arm, this script loops over a set of checkpoint steps and, for each:
  1. downloads only the loadable files (safetensors + config + tokenizer + chat_template)
     from the arm's S3 checkpoint prefix,
  2. serves it with vLLM via the user's EXACT `docker run` command (nova-training-vllm
     v0.34.0, OPTION_MODEL env style), parameterized only by model dir / port / GPUs / TP,
  3. runs the requested eval suites against http://localhost:<port>,
  4. tears the container down and frees the GPUs before the next checkpoint.

Works for both sizes: pick with --model {135M,1.7B} (same Llama arch; 1.7B's single safetensors
fits one H100 at TP=1, so the 8-GPU parallel sweep is unchanged). 1.7B checkpoints live in
us-east-2 — set AWS_DEFAULT_REGION=us-east-2 for those. Generative evals stop on the real training
EOS <|endoftext|> (and, in chatml, the ChatML turn markers) so outputs terminate the trained way.

It does NOT compute perplexity — that is already logged (MLflow / trainer_state.json).

Suites (choose with --suites, default all four):
  gen    - toy + elemental + 0/2/4-shot slope + hand-authored instruction suite
           (greedy + sampled), scored exactly like the endpoint harness. FINAL ckpt only.
  sweep  - toy + elemental accuracy on EACH swept checkpoint (the ICL-emergence curve).
           Fans out across ALL --gpus: one checkpoint per GPU (per TP group) in parallel,
           processed in waves — so 8 GPUs serve 8 checkpoints at once.
  lmeval - lm-eval-harness core suite + mmlu via vLLM `local-completions`. FINAL ckpt only.
  ifeval - lm-eval `ifeval` via vLLM `local-completions` (0-shot, greedy generative). FINAL only.

Examples (run in a Studio terminal / notebook cell):
  python run_all_evals.py --arm sft_low --gpus 0,1,2,3,4,5,6,7   # 8-way parallel sweep (135M)
  python run_all_evals.py --arm sft_low --gpus 0,1,2,3,4,5,6,7 --full-sweep  # FULL suite, all ckpts
  # 1.7B (checkpoints in us-east-2; ~94 sft_low / ~96 raw ckpts):
  AWS_DEFAULT_REGION=us-east-2 python run_all_evals.py --model 1.7B --arm sft_low --full-sweep \
      --run-label sft_low_1p7b --gpus 0,1,2,3,4,5,6,7
  AWS_DEFAULT_REGION=us-east-2 python run_all_evals.py --model 1.7B --arm raw --full-sweep \
      --run-label raw_1p7b --gpus 0,1,2,3,4,5,6,7
  python run_all_evals.py --arm sft_low --gpus 0 --port 8081 --smoke   # fast end-to-end check
  # a VARIANT of an arm (e.g. the BFD-packed sft_low) — same eval datasets as sft_low, but
  # namespaced outputs (eval_out/sft_low_bfd/) + its own checkpoint prefix:
  python run_all_evals.py --arm sft_low --run-label sft_low_bfd --full-sweep \
      --prefix s3://training-nova-models/instruction-pretraining/jsonl-runs/786bd3ed-f5b8-4652-840b-3eee8edcb7f2/checkpoints \
      --final-step 186939 --gpus 0,1,2,3,4,5,6,7
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_local as C  # noqa: E402

# ----- defaults wired to the finished 50B runs, keyed by (model, arm) -----
# 135M runs live in us-west-2; the 1.7B runs in us-east-2 (default training-nova-models bucket) —
# set AWS_DEFAULT_REGION=us-east-2 when evaluating --model 1.7B.
DEFAULT_PREFIXES = {
    "135M": {
        "sft_low": "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-runs/5a78ad3d-5c53-4a2b-9e7c-d59adc684b9d/checkpoints",
        "raw": "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-runs/87694325-e3ce-4622-b27b-a1474edbfbbd/checkpoints",
    },
    "360M": {  # us-east-2. raw checkpoints consolidated into the original prefix (1000-95835).
        "sft_low": "s3://training-nova-models/instruction-pretraining/jsonl-runs/cae31fce-0271-4757-8f3f-1b61b6029341/checkpoints",
        "raw": "s3://training-nova-models/instruction-pretraining/jsonl-runs/6306fa7f-d67a-44f1-9ac1-4c3df3339d47/checkpoints",
    },
    "1.7B": {
        "sft_low": "s3://training-nova-models/instruction-pretraining/jsonl-runs/fc560148-f102-4c88-a446-265c5d7b3e81/checkpoints",
        "raw": "s3://training-nova-models/instruction-pretraining/jsonl-runs/d7336c65-6870-4535-acda-6deba9aa7772/checkpoints",
    },
}
DEFAULT_FINAL = {
    "135M": {"sft_low": 186211, "raw": 190959},  # both 135M 50B runs, completed
    "360M": {"sft_low": 46735, "raw": 95835},    # both full-epoch, completed Dec 2026 (us-east-2)
    "1.7B": {"sft_low": 93470, "raw": 95835},  # both full-epoch, completed Dec 2026
}
# 7 intermediate points + the final step (appended) = 8, which fills one 8-GPU wave for a
# smooth ICL-emergence curve. Override with --sweep-steps.
DEFAULT_SWEEP = [10000, 30000, 60000, 90000, 120000, 150000, 175000]

VLLM_IMAGE = "530615869953.dkr.ecr.us-east-2.amazonaws.com/nova-training-vllm:v0.34.0"
# The vLLM OpenAI server identifies the model by OPTION_MODEL, i.e. the in-container mount
# path. Our docker command always mounts the checkpoint at /opt/ml/model, so that is the
# `model=` id that /v1/completions requires (confirmed via /v1/models).
SERVED_MODEL_ID = "/opt/ml/model"
# Only these files are needed to serve/eval; everything else in a checkpoint is training state.
LOADABLE = ["model.safetensors", "config.json", "generation_config.json",
            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]

CKPT_ROOT = Path(os.environ.get("CKPT_ROOT", "/home/sagemaker-user/ckpts"))
OUT_ROOT = Path(os.environ.get("EVAL_OUT", "/home/sagemaker-user/eval_out"))

# lm-eval task groups. CORE/MMLU are loglikelihood multiple-choice (cheap). GEN is generate_until.
# Added 2026-11-20/21: commonsense (copa/social_iqa/commonsense_qa), reasoning+RC (race/wsc273),
# truthfulqa_mc1/mc2. New gen group: gsm8k, triviaqa.
# DROPPED tasks (don't work in this image's offline env):
#   - logiqa: HF dataset EleutherAI/logiqa ships a legacy .py loader script, rejected by `datasets`
#     ("Dataset scripts are no longer supported").
#   - pubmedqa: bigbio/pubmed_qa never populates the offline cache (prewarm can't fetch it) ->
#     ConnectionError(OfflineModeIsEnabled). Failed on every checkpoint, forcing the slow per-task
#     fallback each time; not worth it for one task.
# run_lm_eval STILL retries task-by-task if a combined run fails, so any future bad task is
# isolated rather than fatal (just slower that run).
LM_EVAL_CORE = ("hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,boolq,sciq,lambada_openai,"
                "copa,social_iqa,commonsense_qa,race,wsc273,truthfulqa_mc1,truthfulqa_mc2")
LM_EVAL_MMLU = "mmlu"
LM_EVAL_GEN = "gsm8k,triviaqa"
# Generative MMLU (lm-eval built-in group `mmlu_generative`, output_type=generate_until: prompts
# "...A. .. B. .. Answer:" and string-matches the generated letter). Run CHATML-ONLY — it measures
# "can the chat-formatted model PRODUCE the answer letter", complementing the completion-only
# loglikelihood `mmlu`. NOT comparable to loglikelihood MMLU numbers.
LM_EVAL_MMLU_GEN = "mmlu_generative"

# Generation temperature for ALL generative tasks (probe suites + lm-eval gen/ifeval/mmlu-gen).
# Default 0.0 = greedy/deterministic (do_sample off). Set via --gen-temp (e.g. 1.0 for sampling);
# when >0 we also flip do_sample=true and pin a seed for reproducibility. MC/loglikelihood is
# temperature-agnostic and never affected. These are MUTATED in main() from the CLI flag.
GEN_TEMP = 0.0
# lm-eval client concurrency per vLLM slot (was hardcoded 4); a 135M model is badly under-utilised
# at 4 in-flight requests. Set via --lm-concurrency in main().
LM_CONC = 4
GEN_SEED = 0


def _gen_kwargs_str(max_gen_toks):
    """Build the lm-eval --gen_kwargs string honoring GEN_TEMP (temp 0 = greedy/do_sample off;
    temp>0 = sampling with do_sample=true + fixed seed)."""
    if GEN_TEMP and GEN_TEMP > 0:
        return f"temperature={GEN_TEMP},do_sample=true,max_gen_toks={max_gen_toks},seed={GEN_SEED}"
    return f"temperature=0,max_gen_toks={max_gen_toks}"


def prewarm_hf_datasets(tokenizer_dir, base_url):
    """Download/cache every lm-eval dataset ONCE, serially, before parallel waves.

    When 8 lm-eval processes start at once they each hit huggingface.co to resolve task
    datasets (mmlu's 57 subjects especially) and trip the anonymous 429 rate limit. Running
    one tiny `--limit 1` pass first populates ~/.cache/huggingface so the parallel workers
    read from disk and never call the Hub concurrently. Best-effort: logs and continues.
    """
    print("\n== pre-warming HF dataset cache (serial, --limit 1) to avoid 429s ==", flush=True)
    margs = (f"model={SERVED_MODEL_ID},base_url={base_url}/completions,"
             f"tokenizer_backend=huggingface,tokenizer={tokenizer_dir},"
             f"tokenized_requests=False,max_length=8000,num_concurrent=4,max_retries=5")
    cmd = ["lm_eval", "--model", "local-completions", "--model_args", margs,
           "--tasks", f"{LM_EVAL_CORE},{LM_EVAL_MMLU},{LM_EVAL_MMLU_GEN},{LM_EVAL_GEN},ifeval",
           "--limit", "1",
           "--output_path", "/tmp/prewarm"]
    r = sh(cmd, check=False)
    if r.returncode == 0:
        print("== HF cache warmed ==", flush=True)
    else:
        print("!! prewarm returned nonzero (continuing; waves will retry)", flush=True)


def sh(cmd, **kw):
    """Run a shell command, echoing it. Returns CompletedProcess (check=True by default)."""
    print("  $", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=kw.pop("check", True),
                          text=True, **kw)


# ========================= checkpoint download =========================
def download_checkpoint(prefix, step, dest):
    """Copy just the loadable files for one checkpoint step into `dest` (idempotent)."""
    dest.mkdir(parents=True, exist_ok=True)
    src = f"{prefix.rstrip('/')}/checkpoint-{step}"
    have = {p.name for p in dest.iterdir()} if dest.exists() else set()
    if "model.safetensors" in have and "config.json" in have:
        print(f"  [skip] {dest} already populated", flush=True)
        return dest
    # One include-filtered recursive copy: cheap, pulls only LOADABLE, no optimizer shards.
    includes = " ".join(f'--include "{f}"' for f in LOADABLE)
    sh(f'aws s3 cp "{src}/" "{dest}/" --recursive --exclude "*" {includes} --only-show-errors')
    missing = [f for f in ("model.safetensors", "config.json", "tokenizer.json") if not (dest / f).exists()]
    if missing:
        raise RuntimeError(f"checkpoint-{step}: missing {missing} after download from {src}")
    return dest


# ========================= vLLM docker serving =========================
def launch_container(model_dir, gpus, tp, port, container_name):
    """Start one detached vLLM container (user's exact docker command). Does not wait."""
    sh(f"docker rm -f {container_name} 2>/dev/null || true", check=False)
    docker = (
        f"docker run --gpus '\"device={gpus}\"' -d --name {container_name} "
        f"--network sagemaker --shm-size=16g "
        f"-v {model_dir}:/opt/ml/model "
        f"-e OPTION_MODEL=/opt/ml/model "
        f"-e OPTION_TENSOR_PARALLEL_SIZE={tp} "
        f"-e OPTION_GPU_MEMORY_UTILIZATION=0.9 "
        f"-e OPTION_MAX_MODEL_LEN=8000 "
        f"-e OPTION_PORT={port} "
        f"{VLLM_IMAGE}"
    )
    sh(docker)


def wait_ready(port, container_name, host_override=None, tries=180):
    """Block until the container's vLLM answers /v1/models. Returns the base URL.

    Studio shares the host net namespace, so http://localhost:<port> reaches the container
    (no -p publish needed). `--vllm-host` overrides the host if ever needed.
    """
    host = host_override or "localhost"
    base = f"http://{host}:{port}/v1"
    for _ in range(tries):  # up to ~15 min for first image pull + load
        try:
            if requests.get(f"{base}/models", timeout=5).ok:
                return base
        except requests.RequestException:
            pass
        time.sleep(5)
    sh(f"docker logs --tail 60 {container_name}", check=False)
    raise RuntimeError(f"vLLM did not come up on port {port} ({container_name}) within 15 min")


def serve(model_dir, gpus, tp, port, container_name, host_override=None):
    """Launch one vLLM container and wait until ready (serial convenience wrapper)."""
    launch_container(model_dir, gpus, tp, port, container_name)
    base = wait_ready(port, container_name, host_override)
    print("  vLLM is up.", flush=True)
    return base



def teardown(container_name):
    sh(f"docker rm -f {container_name} 2>/dev/null || true", check=False)


# ========================= generation suites (ported, single-arm) =========================
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _run_probe_suite(rows, decode, max_tokens, stop, progress_every=200, base_url=None, label="",
                     fmt="completion"):
    """fmt='chatml' wraps each probe's few-shot prompt as a single ChatML user turn (demos+query
    inside one turn); 'completion' sends the bare prompt. Stop policy (per user): NO stop sequences
    at all in EITHER format — always generate exactly max_tokens and keep the full raw text. All
    truncation/extraction/scoring is done OFFLINE from the saved 'prediction' field, so generation
    (the expensive part) never has to be re-run to change how outputs are parsed. The inline
    C.score() below is a convenience first-pass (first-line extraction); the authoritative scoring is
    the offline re-parse of 'prediction'. The `stop` arg is ignored (kept for signature compat)."""
    results = []
    t0 = time.time()
    comp_stop = None   # no stops — generate to max_tokens, parse offline
    cml_stop = None
    # ChatML-only task instruction for ELEMENTAL probes: the raw elemental prompt is bare `x -> y`
    # demonstrations with no task description (unlike toy, which states the task). A chat-tuned model
    # expects an instruction, so prepend one — ONLY for chatml, so the completion variant stays the
    # original pure pattern-induction ICL (and its numbers stay comparable to prior sweeps).
    ELEM_CHATML_INSTR = ("Infer the string transformation from the examples and apply it to the "
                         "final input. Reply with only the transformed string on one line.\n\n")
    for i, probe in enumerate(rows):
        base_prompt = probe["prompt"]
        if fmt == "chatml":
            if str(probe.get("family", "")).startswith("elemental/"):
                base_prompt = ELEM_CHATML_INSTR + base_prompt
            prompt = C.chatml(base_prompt)
        else:
            prompt = base_prompt
        stop_seq = cml_stop if fmt == "chatml" else comp_stop
        text, _ = C.complete(None, prompt, max_tokens=max_tokens, stop=stop_seq,
                             base_url=base_url, served=SERVED_MODEL_ID, **decode)
        sc = C.score(text, probe["answers"], case_sensitive=probe.get("case_sensitive", False))
        results.append({"id": probe["id"], "family": probe["family"],
                        "task_kind": probe.get("task_kind"), "spaced": probe.get("spaced"),
                        **sc, "repetition": C.repetition_metrics(text)})
        if (i + 1) % progress_every == 0:
            print(f"    {label}{i+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    return results


def _aggregate_by_family(results):
    fam = defaultdict(list)
    for r in results:
        fam[r["family"]].append(r)
    return {f: {"n": len(rs), "accuracy": _mean(r["correct"] for r in rs),
                "full_response_accuracy": _mean(r["full_response_correct"] for r in rs),
                "empty_output_rate": _mean(r["empty_output"] for r in rs),
                "looping_rate": _mean(r["repetition"]["looping"] for r in rs),
                "mean_distinct_2": _mean(r["repetition"]["distinct_2"] for r in rs)}
            for f, rs in fam.items()}


def _check_instruction(text, check):
    low = text.lower()
    t = check["type"]
    if t == "contains_any":
        return any(v.lower() in low for v in check["values"])
    if t == "contains_all":
        return all(v.lower() in low for v in check["values"])
    if t == "min_distinct_from":
        return sum(1 for v in check["values"] if v.lower() in low) >= check["min"]
    return False


def run_gen_suites(arm, out_dir, decodes, toy_per_family, elem_per_family, formats,
                   base_url=None, label=""):
    """toy + toy_shots + elemental + instruction suite, per requested decodes AND formats.

    formats is a list drawn from ("completion", "chatml"). Each output file carries a _{fmt}
    suffix; a file that already exists is SKIPPED (per-artifact resume). base_url makes this
    thread-safe for the parallel full-sweep (no module-global state).
    """
    decode_presets = {"greedy": C.GREEDY, "sampled": C.SAMPLED}
    out_dir.mkdir(parents=True, exist_ok=True)

    def need(path):
        if path.exists():
            print(f"  {label}[skip] {path.name} exists", flush=True)
            return False
        return True

    # toy
    toy_rows = C.toy_probes(per_family=toy_per_family, demonstrations=4)
    for fmt in formats:
        for dn in decodes:
            outp = out_dir / f"toy_{dn}_{fmt}.json"
            if not need(outp):
                continue
            res = _run_probe_suite(toy_rows, decode_presets[dn], max_tokens=64, stop=["\n"],
                                   base_url=base_url, label=label, fmt=fmt)
            outp.write_text(json.dumps(
                {"format": fmt, "by_family": _aggregate_by_family(res),
                 "overall_accuracy": _mean(r["correct"] for r in res), "results": res}, indent=2))
            print(f"  {label}[toy/{dn}/{fmt}] overall_acc={_mean(r['correct'] for r in res):.3f}", flush=True)
    # 0/2/4-shot slope (greedy)
    for fmt in formats:
        outp = out_dir / f"toy_shots_{fmt}.json"
        if not need(outp):
            continue
        shots = {}
        for s in (0, 2, 4):
            rows = C.toy_probes_shots(per_family=max(32, toy_per_family // 2), demonstrations=s)
            res = _run_probe_suite(rows, C.GREEDY, max_tokens=64, stop=["\n"], base_url=base_url,
                                   label=label, fmt=fmt)
            shots[str(s)] = {"overall_accuracy": _mean(r["correct"] for r in res),
                             "by_family": {f: v["accuracy"] for f, v in _aggregate_by_family(res).items()},
                             "results": res}
        outp.write_text(json.dumps({arm: shots, "format": fmt}, indent=2))
        print(f"  {label}[toy_shots/{fmt}] 0/2/4 = "
              f"{shots['0']['overall_accuracy']:.3f}/{shots['2']['overall_accuracy']:.3f}/{shots['4']['overall_accuracy']:.3f}", flush=True)
    # elemental
    elem_rows = C.elemental_probes(per_family=elem_per_family, demonstrations=5)
    for fmt in formats:
        for dn in decodes:
            outp = out_dir / f"elemental_{dn}_{fmt}.json"
            if not need(outp):
                continue
            res = _run_probe_suite(elem_rows, decode_presets[dn], max_tokens=64, stop=["\n"],
                                   base_url=base_url, label=label, fmt=fmt)
            atomic = _mean(r["correct"] for r in res if r["task_kind"] == "atomic")
            composite = _mean(r["correct"] for r in res if r["task_kind"] == "composite")
            outp.write_text(json.dumps(
                {"format": fmt, "by_family": _aggregate_by_family(res),
                 "overall_accuracy": _mean(r["correct"] for r in res),
                 "atomic_accuracy": atomic, "composite_accuracy": composite,
                 "plain_accuracy": _mean(r["correct"] for r in res if not r["spaced"]),
                 "spaced_accuracy": _mean(r["correct"] for r in res if r["spaced"]),
                 "results": res}, indent=2))
            print(f"  {label}[elemental/{dn}/{fmt}] overall={_mean(r['correct'] for r in res):.3f} "
                  f"atomic={atomic:.3f} composite={composite:.3f}", flush=True)
    # instruction suite — one file per decode, holding every requested format
    rows = [json.loads(l) for l in (HERE / "instruction_suite.jsonl").read_text().splitlines() if l.strip()]
    for dn in decodes:
        outp = out_dir / f"instruct_{dn}.json"
        if not need(outp):
            continue
        suite = {}
        for fmt in formats:
            res = []
            for row in rows:
                prompt = C.chatml(row["prompt"]) if fmt == "chatml" else row["prompt"]
                # NO stops — generate to max_tokens, keep full raw prediction, parse offline.
                text, _ = C.complete(None, prompt, max_tokens=64, stop=None,
                                     base_url=base_url, served=SERVED_MODEL_ID, **decode_presets[dn])
                res.append({"id": row["id"], "category": row["category"], "prompt": row["prompt"],
                            "prediction": text, "correct": _check_instruction(text, row["check"]),
                            "echoed_prompt": row["prompt"].lower()[:20] in text.lower(),
                            "repetition": C.repetition_metrics(text)})
            by_cat = defaultdict(list)
            for r in res:
                by_cat[r["category"]].append(r)
            suite[f"{arm}:{fmt}"] = {
                "overall_accuracy": _mean(r["correct"] for r in res),
                "echo_rate": _mean(r["echoed_prompt"] for r in res),
                "looping_rate": _mean(r["repetition"]["looping"] for r in res),
                "by_category": {c: _mean(r["correct"] for r in rs) for c, rs in by_cat.items()},
                "results": res}
        outp.write_text(json.dumps(suite, indent=2))
        k = f"{arm}:{formats[0]}"
        print(f"  {label}[instruct/{dn}] acc={suite[k]['overall_accuracy']:.3f} echo={suite[k]['echo_rate']:.3f}", flush=True)


def run_sweep_point(step, toy_per_family, elem_per_family, base_url=None):
    """ICL accuracy only, for the emergence curve. Greedy."""
    lbl = f"step{step} "
    toy = _run_probe_suite(C.toy_probes(per_family=toy_per_family, demonstrations=4),
                           C.GREEDY, max_tokens=64, stop=["\n"], base_url=base_url, label=lbl)
    elem = _run_probe_suite(C.elemental_probes(per_family=elem_per_family, demonstrations=5),
                            C.GREEDY, max_tokens=64, stop=["\n"], base_url=base_url, label=lbl)
    return {"step": step,
            "toy_overall": _mean(r["correct"] for r in toy),
            "toy_by_family": {f: v["accuracy"] for f, v in _aggregate_by_family(toy).items()},
            "elemental_overall": _mean(r["correct"] for r in elem),
            "elemental_atomic": _mean(r["correct"] for r in elem if r["task_kind"] == "atomic"),
            "elemental_composite": _mean(r["correct"] for r in elem if r["task_kind"] == "composite")}


# ========================= lm-eval harness =========================
# Base task yaml (relative to the installed lm_eval package) for each generative task we override.
# Per user: NO stop sequences — every generative task generates to max_gen_toks and the full text is
# saved in samples_*.jsonl for OFFLINE parsing/scoring (so generation never has to be re-run to
# change truncation/extraction). We can't push `until` through --gen_kwargs (simple_parse_args_string
# comma-splits), so we write include-based override yamls (loaded via --include_path) that set
# generation_kwargs.until = [] (empty). The override keeps the SAME task name, so sample
# filenames/dirs are unchanged.
_GEN_TASK_BASE = {  # task -> yaml path under lm_eval/tasks
    "gsm8k": "gsm8k/gsm8k.yaml",
    "triviaqa": "triviaqa/default.yaml",
    "ifeval": "ifeval/ifeval.yaml",
}


def _write_stop_overrides(tasks, chat):
    """For each generative task in `tasks`, write an include-based override yaml that keeps the base
    config but sets generation_kwargs.until = [] (NO stops -> generate to max_gen_toks; parse the
    full saved generation offline). `chat` is accepted for signature compatibility but does not change
    the stops (none either way). Returns include_dir or None."""
    try:
        import lm_eval
        tasks_root = Path(lm_eval.__file__).resolve().parent / "tasks"
    except Exception as e:
        print(f"  !! cannot locate lm_eval tasks dir for stop-override ({e}); "
              f"falling back to task-default stops", flush=True)
        return None
    want = [t.strip() for t in tasks.split(",") if t.strip() in _GEN_TASK_BASE]
    if not want:
        return None
    inc_dir = Path(tempfile.mkdtemp(prefix="lmeval_stops_"))
    for t in want:
        base_path = tasks_root / _GEN_TASK_BASE[t]
        if not base_path.exists():
            print(f"  !! base yaml {base_path} missing; skipping stop-override for {t}", flush=True)
            continue
        # until: [] -> no stop sequences; the model generates to max_gen_toks. The full generation is
        # logged to samples_*.jsonl (resps/filtered_resps) for offline re-parse/scoring. do_sample
        # matches GEN_TEMP (greedy at temp 0; sampling when --gen-temp>0, CLI gen_kwargs also agrees).
        _ds = "true" if (GEN_TEMP and GEN_TEMP > 0) else "false"
        text = (
            f'include: "{base_path}"\n'
            f"task: {t}\n"
            f"generation_kwargs:\n"
            f"  until: []\n"
            f"  do_sample: {_ds}\n"
        )
        (inc_dir / f"{t}_stops.yaml").write_text(text)
        print(f"  [stops] {t}: until=[] (generate to max_gen_toks, parse offline)", flush=True)
    return inc_dir


def run_lm_eval(served, base, tokenizer_dir, out_dir, tasks, kind="mc", chat=False, limit=None):
    """Run lm-eval over the local vLLM server.

    `base` is http://<host>:<port>/v1. `kind` selects request shape:
      - "mc"     loglikelihood multiple-choice (hellaswag/arc/mmlu/...): needs a tokenizer to
                 compute context lengths -> tokenizer_backend=huggingface. batch_size 16.
      - "ifeval" generative instruction-following: tokenizer_backend=None, greedy, 0-shot, bs 1.
      - "gen"    other generative (gsm8k/triviaqa): greedy generate_until, bs 1, task-default fewshot.
    `chat=True` adds --apply_chat_template, wrapping each request's context in the model's ChatML
    template (chat_template.jinja in the checkpoint dir). For MC/loglikelihood this is a NON-STANDARD
    probe (not comparable to published completion-format numbers) but lets us measure the sft_low
    model in the format it was trained on. chat needs the chat-completions endpoint so the template's
    assistant-open marker is honored.

    429-proofing: HF_HUB_OFFLINE=1 reads the warmed cache (no Hub calls). num_concurrent modest (4).
    """
    endpoint = "chat/completions" if chat else "completions"
    model_kind = "local-chat-completions" if chat else "local-completions"
    url = f"{base}/{endpoint}"
    if kind == "ifeval":
        margs = (f"model={served},base_url={url},tokenizer_backend=None,tokenized_requests=False,"
                 f"max_length=8000,num_concurrent={LM_CONC},max_retries=5")
        extra = ["--num_fewshot", "0", "--gen_kwargs", _gen_kwargs_str(1024),
                 "--batch_size", "1"]
    elif kind == "gen":
        margs = (f"model={served},base_url={url},tokenizer_backend=None,tokenized_requests=False,"
                 f"max_length=8000,num_concurrent={LM_CONC},max_retries=5")
        extra = ["--gen_kwargs", _gen_kwargs_str(512), "--batch_size", "1"]
    else:  # mc
        margs = (f"model={served},base_url={url},tokenizer_backend=huggingface,"
                 f"tokenizer={tokenizer_dir},tokenized_requests=False,"
                 f"max_length=8000,num_concurrent={LM_CONC},max_retries=5")
        extra = ["--batch_size", "16"]
    base_cmd = ["lm_eval", "--model", model_kind, "--model_args", margs,
                "--output_path", str(out_dir), "--log_samples"] + extra
    if chat:
        base_cmd += ["--apply_chat_template"]
    if limit is not None:
        base_cmd += ["--limit", str(limit)]   # cap docs per task (e.g. triviaqa subsample)
    # Generative tasks: inject a stop on the real training EOS (<|endoftext|>) — plus the ChatML turn
    # markers when chat — via an include-based task override (same task name, so sample filenames are
    # unchanged; include_path tasks override built-ins of the same name). MC (loglikelihood) needs no
    # stop. If the override can't be built, we fall back to task-default stops (logged in the helper).
    if kind in ("gen", "ifeval"):
        inc_dir = _write_stop_overrides(tasks, chat)
        if inc_dir is not None:
            base_cmd += ["--include_path", str(inc_dir)]
    out_dir.mkdir(parents=True, exist_ok=True)
    # Offline env: datasets load from the warmed cache; no Hub resolution -> no 429.
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    # Try the combined run first (fast). If it fails (e.g. one task's dataset won't load and
    # aborts the whole invocation — see the logiqa note above), retry task-by-task so a single
    # bad task is isolated and skipped rather than losing every task on this checkpoint.
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    r = sh(base_cmd + ["--tasks", tasks], env=env, check=False)
    if r.returncode == 0 or len(task_list) == 1:
        if r.returncode != 0:
            print(f"  !! lm-eval task {task_list[0]} failed (returncode {r.returncode})", flush=True)
        return
    print(f"  !! combined lm-eval failed (rc {r.returncode}); retrying {len(task_list)} tasks "
          f"individually to isolate the bad one(s)", flush=True)
    for t in task_list:
        rt = sh(base_cmd + ["--tasks", t], env=env, check=False)
        if rt.returncode != 0:
            print(f"  !! lm-eval task '{t}' FAILED (rc {rt.returncode}) — skipping it", flush=True)


# ========================= per-checkpoint orchestration =========================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["raw", "sft_low"],
                    help="selects which eval DATASETS/format the arm uses (raw vs sft_low). For a "
                         "variant of an arm (e.g. the BFD-packed sft_low), keep --arm sft_low and "
                         "set --run-label + --prefix to point at the variant's checkpoints.")
    ap.add_argument("--run-label", default=None,
                    help="namespaces outputs + ckpt cache so a variant run doesn't collide with the "
                         "base arm. Defaults to --arm. E.g. --arm sft_low --run-label sft_low_bfd "
                         "writes eval_out/sft_low_bfd/ instead of eval_out/sft_low/.")
    ap.add_argument("--model", default="135M", choices=["135M", "360M", "1.7B"],
                    help="which model size's default checkpoint prefix/final-step to use (mirrors "
                         "launch_stream50b.py). 1.7B checkpoints are in us-east-2 — set "
                         "AWS_DEFAULT_REGION=us-east-2. Overridden by --prefix/--final-step.")
    ap.add_argument("--prefix", default=None, help="S3 checkpoints prefix (defaults per model+arm)")
    ap.add_argument("--final-step", type=int, default=None, help="final checkpoint step")
    ap.add_argument("--sweep-steps", default=None,
                    help="comma list for the ICL-emergence sweep; default 20000,60000,100000,140000,<final>")
    ap.add_argument("--gpus", default="0", help="comma GPU ids for docker --gpus device=")
    ap.add_argument("--tp", type=int, default=1, help="OPTION_TENSOR_PARALLEL_SIZE")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--vllm-host", default=None,
                    help="host to reach the vLLM container at (default: localhost — the kernel "
                         "shares the host net namespace in Studio)")
    ap.add_argument("--suites", default="gen,sweep,lmeval,ifeval")
    ap.add_argument("--skip-mc", action="store_true",
                    help="within the lmeval suite, SKIP the MC/loglikelihood run (lm_eval_completion) "
                         "and only do the generative lm-eval tasks (gsm8k/triviaqa/mmlu-gen). Use for "
                         "a --gen-temp re-run where MC is temperature-agnostic and already computed "
                         "under the temp-0 run-label — avoids pointlessly recomputing mmlu's 57 "
                         "loglikelihood subtasks.")
    ap.add_argument("--full-sweep", action="store_true",
                    help="run the FULL suite (gen+lmeval+ifeval) on EVERY swept checkpoint, not "
                         "just the final one. Default sweep steps become ALL 1000-step checkpoints "
                         "up to final. Outputs land in <out>/step-<N>/. Overnight-scale job.")
    ap.add_argument("--save-every", type=int, default=1000,
                    help="checkpoint stride on S3 (save_steps); used to enumerate all steps for --full-sweep")
    ap.add_argument("--sweep-stride", type=int, default=1,
                    help="for --full-sweep, evaluate every Nth saved checkpoint (default 1 = all). "
                         "N=2 -> every other checkpoint (~halves sweep time); the final step is "
                         "always included. Lowers curve resolution but same final-ckpt result.")
    ap.add_argument("--triviaqa-limit", type=int, default=None,
                    help="cap triviaqa to the first N docs (of 17944). When set, triviaqa is split "
                         "into its own lm_eval_triviaqa_{fmt}/ variant with --limit N (gsm8k stays "
                         "full in lm_eval_gen_{fmt}/). Big speedup for the no-stop generate-to-max "
                         "gen suite; slightly noisier triviaqa metric. Not comparable to full-triviaqa "
                         "runs on other arms.")
    ap.add_argument("--lm-concurrency", type=int, default=4,
                    help="lm-eval num_concurrent per vLLM slot for gen/ifeval/mc runs (default 4). "
                         "Small models (135M/360M) are client-bound at 4; 32-64 is typically much faster.")
    ap.add_argument("--gen-temp", type=float, default=0.0,
                    help="generation temperature for ALL generative tasks (probe suites + lm-eval "
                         "gen/ifeval/mmlu-gen). Default 0.0 = greedy/deterministic. Set 1.0 to sample "
                         "(do_sample=true + fixed seed). MC/loglikelihood is unaffected. Use a "
                         "separate --run-label (e.g. *_t1) so temp-0 results aren't overwritten.")
    ap.add_argument("--cleanup-checkpoints", action="store_true",
                    help="delete each checkpoint's downloaded weights from CKPT_ROOT right after its "
                         "evals finish (container already torn down). Keeps peak disk at ~one "
                         "checkpoint instead of accumulating all of them — essential for the 1.7B "
                         "sweep (~3.6GB/ckpt x ~95 ckpts would be ~340GB otherwise). Eval OUTPUTS in "
                         "eval_out/ are untouched. Re-runs re-download.")
    ap.add_argument("--toy-per-family", type=int, default=128)
    ap.add_argument("--elem-per-family", type=int, default=64)
    ap.add_argument("--decodes", default="greedy",
                    help="decode presets for the gen suites (comma-sep): greedy (temp 0) and/or "
                         "sampled (temp 0.7). Default greedy-only — sampled was dropped to halve "
                         "toy/elemental/instruct gen time (lm-eval is already greedy-only). "
                         "Pass --decodes greedy,sampled to restore both.")
    ap.add_argument("--formats", default="completion,chatml",
                    help="prompt formats to evaluate: completion and/or chatml (comma-sep). "
                         "chatml wraps prompts in the model's ChatML template; for MC tasks it is "
                         "a non-standard probe.")
    ap.add_argument("--smoke", action="store_true",
                    help="final ckpt only, tiny counts, skip lmeval/ifeval")
    args = ap.parse_args()

    # Apply generation temperature (default 0 = greedy). When >0, sample: pin the module globals
    # (used by lm-eval gen_kwargs + the stop-override YAML) AND mutate C.GREEDY so the probe suites
    # (toy/elemental/instruct), which decode via C.GREEDY, sample too. MC is untouched.
    global GEN_TEMP, LM_CONC
    GEN_TEMP = args.gen_temp
    LM_CONC = max(1, args.lm_concurrency)
    if GEN_TEMP and GEN_TEMP > 0:
        C.GREEDY = {"temperature": GEN_TEMP, "top_p": 1.0, "repetition_penalty": 1.0, "seed": GEN_SEED}
        print(f"== GEN TEMP = {GEN_TEMP} (sampling; do_sample=true, seed={GEN_SEED}) — generative "
              f"tasks only; MC/loglikelihood unaffected ==", flush=True)

    arm = args.arm
    # Namespaces outputs + ckpt cache so variant/size runs stay separate. GUARD: for non-135M models
    # without an explicit --run-label, auto-suffix the size (e.g. sft_low -> sft_low_1p7b) so a
    # forgotten flag can NEVER write 1.7B results into the 135M eval_out/<arm>/ folder.
    if args.run_label:
        label = args.run_label
    elif args.model != "135M":
        size_tag = args.model.replace(".", "p").lower()  # 1.7B -> 1p7b
        label = f"{arm}_{size_tag}"
        print(f"  [guard] --model {args.model} with no --run-label -> writing to eval_out/{label}/ "
              f"(not eval_out/{arm}/, which is 135M). Pass --run-label to override.", flush=True)
    else:
        label = arm
    prefix = args.prefix or DEFAULT_PREFIXES[args.model][arm]
    final_step = args.final_step or DEFAULT_FINAL[args.model][arm]
    if final_step is None:
        sys.exit(f"--final-step required for model={args.model} arm={arm} "
                 f"(no default; set it once the run completes)")
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    decodes = [d.strip() for d in args.decodes.split(",") if d.strip()]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    assert all(f in ("completion", "chatml") for f in formats), f"bad --formats {formats}"
    served = SERVED_MODEL_ID  # the vLLM-served id is the in-container mount path
    out_dir = OUT_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        args.toy_per_family, args.elem_per_family = 4, 2
        suites &= {"gen", "sweep"}
        sweep_steps = [final_step]
    elif args.full_sweep:
        # Every save_steps checkpoint up to (and including) the final step, optionally thinned by
        # --sweep-stride (e.g. stride 2 = every other checkpoint, ~halving sweep time). The final
        # step is ALWAYS kept regardless of stride.
        every = list(range(args.save_every, final_step, args.save_every))
        if args.sweep_stride > 1:
            every = every[::args.sweep_stride]
        sweep_steps = sorted(set(every + [final_step]))
    else:
        if args.sweep_steps:
            sweep_steps = [int(x) for x in args.sweep_steps.split(",")]
        else:
            sweep_steps = DEFAULT_SWEEP + [final_step]
        sweep_steps = sorted({s for s in sweep_steps if s <= final_step})

    print(f"== arm={arm} final={final_step} suites={sorted(suites)} "
          f"gpus={args.gpus} tp={args.tp} port={args.port} ==")
    print(f"   prefix={prefix}")
    print(f"   sweep_steps={sweep_steps if 'sweep' in suites else '(sweep off)'}")

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]

    # ---- sweep: fan out across all GPUs (one checkpoint per GPU per wave) ----
    # Normal mode: ICL probes only per checkpoint (fast emergence curve).
    # --full-sweep:  gen + lmeval + ifeval per checkpoint, into out_dir/step-<N>/.
    sweep_results = []
    if "sweep" in suites or args.full_sweep:
        per_model = max(1, args.tp)
        slots = [gpu_list[i:i + per_model] for i in range(0, len(gpu_list), per_model)]
        slots = [s for s in slots if len(s) == per_model] or [gpu_list[:per_model]]
        n_parallel = len(slots)
        mode = "FULL (gen+lmeval+ifeval)" if args.full_sweep else "ICL probes"
        print(f"\n== sweep [{mode}]: {len(sweep_steps)} checkpoints across {n_parallel} parallel "
              f"slot(s) of {per_model} GPU(s) each ==", flush=True)

        def artifacts_complete(sdir):
            """True iff EVERY requested (suite, format, task-group) output already exists, so we
            can skip spinning up the container. Per-artifact — unlike the old all-or-nothing
            _icl.json gate, this returns False when only NEW variants (chatml / new tasks) are
            missing, so a resume run fills exactly those gaps."""
            if "gen" in suites:
                for fmt in formats:
                    for dn in decodes:
                        if not (sdir / f"toy_{dn}_{fmt}.json").exists():
                            return False
                        if not (sdir / f"elemental_{dn}_{fmt}.json").exists():
                            return False
                    if not (sdir / f"toy_shots_{fmt}.json").exists():
                        return False
                for dn in decodes:
                    if not (sdir / f"instruct_{dn}.json").exists():
                        return False
            if "lmeval" in suites:
                # MC/loglikelihood is COMPLETION-ONLY: lm-eval's chat-completions endpoint raises
                # "Loglikelihood is not supported for chat completions", so a chatml MC variant is
                # impossible (not a bug — the chat API only returns text, not per-token logprobs).
                if not args.skip_mc and not (sdir / "lm_eval_completion" / "_done").exists():
                    return False
                # gen tasks (gsm8k/triviaqa) ARE generative -> both formats. With --triviaqa-limit,
                # triviaqa is split into its own lm_eval_triviaqa_{fmt} dir (gsm8k stays in lm_eval_gen).
                for fmt in formats:
                    if not (sdir / f"lm_eval_gen_{fmt}" / "_done").exists():
                        return False
                    if args.triviaqa_limit and not (sdir / f"lm_eval_triviaqa_{fmt}" / "_done").exists():
                        return False
                # generative MMLU is chatml-only (lmeval_variant writes lm_eval_mmlu_gen_chatml).
                if "chatml" in formats and not (sdir / "lm_eval_mmlu_gen_chatml" / "_done").exists():
                    return False
            if "ifeval" in suites:
                for fmt in formats:
                    if not (sdir / f"lm_eval_ifeval_{fmt}" / "_done").exists():
                        return False
            return True

        def lmeval_variant(served_, base_, mdir_, sdir, subdir, tasks, kind, fmt, limit=None):
            """Run one lm-eval variant into sdir/subdir_{fmt}, skipping if its _done marker exists."""
            od = sdir / f"{subdir}_{fmt}"
            if (od / "_done").exists():
                print(f"  [skip] {od.name}/_done exists", flush=True)
                return
            run_lm_eval(served_, base_, str(mdir_), od, tasks, kind=kind, chat=(fmt == "chatml"),
                        limit=limit)
            (od / "_done").touch()

        def _eval_one(step, slot_gpus, port):
            container = f"vllm-smollm2-{label}-sweep-{port}"
            lbl = f"s{step} "
            sdir = out_dir / f"step-{step}"
            # Per-artifact resume: only skip the (expensive) container spin-up if EVERY requested
            # variant is already on disk. New formats/tasks correctly trigger a (partial) re-run.
            if args.full_sweep and artifacts_complete(sdir):
                print(f"  {lbl}[skip] all requested artifacts present -> {sdir}", flush=True)
                icl = sdir / "_icl.json"
                return json.loads(icl.read_text()) if icl.exists() else None
            try:
                mdir = download_checkpoint(prefix, step, CKPT_ROOT / f"{label}-{step}")
                launch_container(mdir, ",".join(slot_gpus), per_model, port, container)
                base = wait_ready(port, container, args.vllm_host)
                print(f"  [up] checkpoint-{step} on gpu(s) {','.join(slot_gpus)} port {port}", flush=True)
                # always compute the ICL summary point for the curve
                pt = run_sweep_point(step, args.toy_per_family, args.elem_per_family, base_url=base)
                print(f"  {lbl}toy={pt['toy_overall']:.3f} elem={pt['elemental_overall']:.3f}", flush=True)
                if args.full_sweep:
                    if "gen" in suites:
                        run_gen_suites(arm, sdir, decodes, args.toy_per_family, args.elem_per_family,
                                       formats, base_url=base, label=lbl)
                    if "lmeval" in suites:
                        # MC is loglikelihood -> completion-only (chat endpoint can't do loglikelihood).
                        # --skip-mc omits it (temperature-agnostic; reuse temp-0 MC for a temp-1 run).
                        if not args.skip_mc:
                            lmeval_variant(served, base, mdir, sdir, "lm_eval",
                                           f"{LM_EVAL_CORE},{LM_EVAL_MMLU}", "mc", "completion")
                        # gen tasks are generative -> run every requested format. If --triviaqa-limit
                        # is set, split triviaqa into its OWN limited variant (gsm8k stays full).
                        for fmt in formats:
                            if args.triviaqa_limit:
                                lmeval_variant(served, base, mdir, sdir, "lm_eval_gen",
                                               "gsm8k", "gen", fmt)
                                lmeval_variant(served, base, mdir, sdir, "lm_eval_triviaqa",
                                               "triviaqa", "gen", fmt, limit=args.triviaqa_limit)
                            else:
                                lmeval_variant(served, base, mdir, sdir, "lm_eval_gen",
                                               LM_EVAL_GEN, "gen", fmt)
                        # generative MMLU: CHATML-ONLY (the chat-format "produce the letter" probe;
                        # loglikelihood mmlu above is the completion MC). Uses lm-eval's built-in
                        # mmlu_generative (generate_until + first-line-letter extraction).
                        if "chatml" in formats:
                            lmeval_variant(served, base, mdir, sdir, "lm_eval_mmlu_gen",
                                           LM_EVAL_MMLU_GEN, "gen", "chatml")
                    if "ifeval" in suites:
                        for fmt in formats:
                            lmeval_variant(served, base, mdir, sdir, "lm_eval_ifeval",
                                           "ifeval", "ifeval", fmt)
                    (sdir / "_icl.json").write_text(json.dumps(pt))  # curve point + legacy marker
                    print(f"  {lbl}FULL suite done -> {sdir}", flush=True)
                return pt
            except Exception as e:  # one checkpoint failing must NOT kill the 187-run job
                print(f"  !! {lbl}FAILED: {e} (skipping this checkpoint, continuing)", flush=True)
                (out_dir / "failures.log").open("a").write(f"step {step}: {e}\n")
                return None
            finally:
                teardown(container)
                # Free the ~3.6GB (1.7B) weights once the container is down, so disk stays at
                # ~one checkpoint instead of accumulating all of them. Outputs in sdir are untouched.
                if args.cleanup_checkpoints:
                    cdir = CKPT_ROOT / f"{label}-{step}"
                    try:
                        shutil.rmtree(cdir)
                        print(f"  {lbl}[cleanup] removed {cdir}", flush=True)
                    except FileNotFoundError:
                        pass
                    except Exception as ce:
                        print(f"  {lbl}[cleanup] could not remove {cdir}: {ce}", flush=True)

        from concurrent.futures import ThreadPoolExecutor
        # Pre-warm the HF dataset cache serially on one server so the parallel waves don't
        # all hammer huggingface.co at once (429 rate limit). Uses the final checkpoint
        # (already needed/downloaded) on the first slot.
        if args.full_sweep and "lmeval" in suites:
            warm_dir = download_checkpoint(prefix, final_step, CKPT_ROOT / f"{label}-{final_step}")
            wc = f"vllm-smollm2-{label}-prewarm"
            launch_container(warm_dir, ",".join(slots[0]), per_model, args.port, wc)
            try:
                wbase = wait_ready(args.port, wc, args.vllm_host)
                prewarm_hf_datasets(str(warm_dir), wbase)
            except Exception as e:
                print(f"!! prewarm skipped: {e}", flush=True)
            finally:
                teardown(wc)

        for w in range(0, len(sweep_steps), n_parallel):
            wave = sweep_steps[w:w + n_parallel]
            print(f"\n-- wave {w//n_parallel + 1}/{(len(sweep_steps)+n_parallel-1)//n_parallel}: "
                  f"checkpoints {wave} --", flush=True)
            with ThreadPoolExecutor(max_workers=n_parallel) as ex:
                futs = [ex.submit(_eval_one, step, slots[i], args.port + i)
                        for i, step in enumerate(wave)]
                for f in futs:
                    r = f.result()
                    if r:
                        sweep_results.append(r)
            sweep_results.sort(key=lambda p: p["step"])
            (out_dir / "icl_sweep.json").write_text(json.dumps(
                {"arm": arm, "points": sweep_results}, indent=2))

    # ---- final checkpoint: full suite (only when NOT a full-sweep; full-sweep already covers it) ----
    need_final = (suites & {"gen", "lmeval", "ifeval"}) and not args.full_sweep
    if need_final:
        print(f"\n-- final checkpoint-{final_step} --", flush=True)
        container = f"vllm-smollm2-{label}-{args.port}"
        mdir = download_checkpoint(prefix, final_step, CKPT_ROOT / f"{label}-{final_step}")
        base = serve(mdir, args.gpus, args.tp, args.port, container, args.vllm_host)
        try:
            if "gen" in suites:
                run_gen_suites(arm, out_dir, decodes, args.toy_per_family, args.elem_per_family,
                               formats, base_url=base)
            if "lmeval" in suites:
                # MC/loglikelihood is completion-only (chat endpoint can't do loglikelihood).
                # --skip-mc omits it (temperature-agnostic; reuse temp-0 MC for a temp-1 run).
                if not args.skip_mc:
                    run_lm_eval(served, base, str(mdir), out_dir / "lm_eval_completion",
                                f"{LM_EVAL_CORE},{LM_EVAL_MMLU}", kind="mc", chat=False)
                for fmt in formats:
                    if args.triviaqa_limit:
                        run_lm_eval(served, base, str(mdir), out_dir / f"lm_eval_gen_{fmt}",
                                    "gsm8k", kind="gen", chat=(fmt == "chatml"))
                        run_lm_eval(served, base, str(mdir), out_dir / f"lm_eval_triviaqa_{fmt}",
                                    "triviaqa", kind="gen", chat=(fmt == "chatml"),
                                    limit=args.triviaqa_limit)
                    else:
                        run_lm_eval(served, base, str(mdir), out_dir / f"lm_eval_gen_{fmt}",
                                    LM_EVAL_GEN, kind="gen", chat=(fmt == "chatml"))
                # generative MMLU: chatml-only (complements the completion loglikelihood mmlu).
                if "chatml" in formats:
                    run_lm_eval(served, base, str(mdir), out_dir / "lm_eval_mmlu_gen_chatml",
                                LM_EVAL_MMLU_GEN, kind="gen", chat=True)
            if "ifeval" in suites:
                for fmt in formats:
                    run_lm_eval(served, base, str(mdir), out_dir / f"lm_eval_ifeval_{fmt}",
                                "ifeval", kind="ifeval", chat=(fmt == "chatml"))
        finally:
            teardown(container)
            if args.cleanup_checkpoints:
                cdir = CKPT_ROOT / f"{label}-{final_step}"
                try:
                    shutil.rmtree(cdir)
                    print(f"  [cleanup] removed {cdir}", flush=True)
                except FileNotFoundError:
                    pass
                except Exception as ce:
                    print(f"  [cleanup] could not remove {cdir}: {ce}", flush=True)

    print(f"\n== DONE arm={arm}. Outputs under {out_dir} ==")
    print("   (copy eval_out/ back to the repo for summarize.py)")


if __name__ == "__main__":
    main()
