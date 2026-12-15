"""Part B entry: GPU batch eval over ALL checkpoints of both arms.

Runs inside a SageMaker training job (vllm/torch image + deepspeed). Does four things
and writes everything to /opt/ml/output/data (SageMaker uploads it to S3):

  1. reconstruct(): for every checkpoint of both arms, build an HF model dir. Final
     checkpoints already have model.safetensors; intermediate ones carry only DeepSpeed
     ZeRO shards, so we run the shipped zero_to_fp32.py and copy config/tokenizer from
     the final checkpoint (identical architecture across steps).
  2. perplexity(): teacher-forced NLL / perplexity on the three held-out JSONL
     validation renderings (raw, sft_low, sft_high) for every checkpoint.
  3. acquisition(): greedy generation + exact-match scoring on the toy and ElementalTask
     ICL suites for every checkpoint -> per-family accuracy curves.
  4. lm_eval_final(): lm-eval-harness core suite on the two FINAL models (loglikelihood).

Channels (SageMaker): assets/ (final-checkpoint config+tokenizer fallback not needed —
we pull config/tokenizer from each run's own final checkpoint), ckpt_raw/, ckpt_sft_low/
(the full checkpoints/ prefixes), val/ (the three validation renderings).

All paths are parameterized via env/argv so the same script runs locally for a smoke test.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

TOKENS_PER_STEP = 262144  # from the launch config: global batch tokens


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- scoring
import re


def normalize(text, case_sensitive=False):
    value = re.sub(r"\s+", " ", text.strip())
    return value if case_sensitive else value.casefold()


def first_line(text):
    s = text.strip()
    return s.splitlines()[0] if s else ""


def score_one(prediction, answers, case_sensitive=False):
    extracted = first_line(prediction)
    accepted = {normalize(a, case_sensitive) for a in answers}
    return normalize(extracted, case_sensitive) in accepted


# ------------------------------------------------------------------- checkpoint rebuild
def find_hf_dir(mount):
    """Return the directory under `mount` that holds model.safetensors + config.json.

    SageMaker mounts a channel at /opt/ml/input/data/<channel>/; depending on the S3 key
    layout the files may be at the root or one level down. Search a couple levels.
    """
    mount = Path(mount)
    for cand in [mount, *[p.parent for p in mount.rglob("model.safetensors")]]:
        if (cand / "model.safetensors").is_file() and (cand / "config.json").is_file():
            return cand
    return None


def reconstruct_checkpoint(ckpt_dir, meta_src, out_dir):
    """Produce an HF-loadable dir at out_dir from a Trainer/DeepSpeed checkpoint.

    meta_src is the run's FINAL checkpoint dir (has config.json + tokenizer + chat template).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(ckpt_dir)
    hf = find_hf_dir(ckpt_dir)
    if hf is not None:
        # Complete HF checkpoint present: copy the needed files (+ tokenizer from meta_src
        # if this checkpoint dir happens to lack it).
        meta_hf = find_hf_dir(meta_src) or Path(meta_src)
        for f in ("model.safetensors", "config.json", "generation_config.json",
                  "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src = hf / f
            if not src.is_file():
                src = meta_hf / f
            if src.is_file():
                (out_dir / f).write_bytes(src.read_bytes())
        return out_dir
    log(f"[reconstruct] WARNING: no model.safetensors under {ckpt_dir}; "
        f"contents={[p.name for p in ckpt_dir.iterdir()]}; attempting ZeRO reconstruction")
    # Intermediate: convert ZeRO shards -> consolidated fp32 state_dict -> safetensors.
    import torch
    from safetensors.torch import save_file
    z2fp = ckpt_dir / "zero_to_fp32.py"
    if not z2fp.is_file():  # intermediate ckpts lack the helper; use the one from meta_src
        z2fp = Path(meta_src) / "zero_to_fp32.py"
    # zero_to_fp32.py writes a consolidated bin; call its API directly.
    sys.path.insert(0, str(z2fp.parent))
    from zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    state = get_fp32_state_dict_from_zero_checkpoint(str(ckpt_dir))
    # Trainer/DeepSpeed may prefix keys; strip a leading "module." if present.
    state = { (k[7:] if k.startswith("module.") else k): v.to(torch.bfloat16) for k, v in state.items() }
    save_file(state, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "chat_template.jinja"):
        src = Path(meta_src) / f
        if src.is_file():
            (out_dir / f).write_bytes(src.read_bytes())
    return out_dir


# ------------------------------------------------------------------------- perplexity
def load_val_texts(val_base, max_docs):
    """Read {text} rows from a validation channel's JSONL parts (channel = one rendering)."""
    rows = []
    for part in sorted(Path(val_base).glob("*.jsonl")):
        for line in part.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line)["text"])
                if len(rows) >= max_docs:
                    return rows
    return rows


def perplexity(model, tokenizer, texts, device, max_len, add_bos=False, add_eos=False):
    import torch
    total_nll, total_tok = 0.0, 0
    with torch.inference_mode():
        for text in texts:
            ids = tokenizer(text, add_special_tokens=False, truncation=True,
                            max_length=max_len)["input_ids"]
            if add_bos and tokenizer.bos_token_id is not None:
                ids = [tokenizer.bos_token_id] + ids
            if add_eos and tokenizer.eos_token_id is not None:
                ids = ids + [tokenizer.eos_token_id]
            if len(ids) < 2:
                continue
            t = torch.tensor([ids], device=device)
            out = model(input_ids=t, labels=t)
            n = len(ids) - 1
            total_nll += out.loss.item() * n
            total_tok += n
    nll = total_nll / total_tok if total_tok else float("nan")
    return {"nll": nll, "perplexity": math.exp(min(700, nll)), "target_tokens": total_tok}


# ------------------------------------------------------------------------- acquisition
def run_generation_suite(model, tokenizer, probes, device, max_new_tokens, max_ctx):
    import torch
    fam = defaultdict(list)
    with torch.inference_mode():
        for pr in probes:
            enc = tokenizer(pr["prompt"], add_special_tokens=False, return_tensors="pt").to(device)
            if enc.input_ids.shape[1] + max_new_tokens > max_ctx:
                continue
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
            pred = tokenizer.decode(gen[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
            fam[pr["family"]].append(score_one(pred, pr["answers"], pr.get("case_sensitive", False)))
    return {f: sum(v) / len(v) for f, v in fam.items()}


# ------------------------------------------------------------------------------- main
def checkpoints_in(prefix, keep_steps=None):
    cks = [p for p in Path(prefix).glob("checkpoint-*") if p.is_dir()]
    cks = sorted(cks, key=lambda p: int(p.name.split("-")[1]))
    if keep_steps is not None:
        # Only the checkpoints whose uploads are complete (have model.safetensors).
        # The earlier intermediate checkpoints were clobbered by multi-node S3 sync
        # (only ranks 8-15 survived, no mp_rank_00_model_states.pt), so just keep the
        # explicitly-requested complete steps plus the final checkpoint.
        final = cks[-1]
        chosen = [c for c in cks if int(c.name.split("-")[1]) in keep_steps or c is final]
        cks = chosen
    return cks


def run_arm(arm, ckpt_dirs, meta_src, work, val_channels, probes_toy, probes_elem,
            device, max_ctx, perplexity_docs, add_eos):
    """ckpt_dirs: list of (step, path) for the already-mounted checkpoints of this arm.
    val_channels: {rendering: path} to each validation channel mount."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    results = []
    ckpt_dirs = sorted(ckpt_dirs, key=lambda sp: sp[0])
    log(f"[{arm}] evaluating {len(ckpt_dirs)} checkpoints: {[s for s, _ in ckpt_dirs]}")
    val_sets = {r: load_val_texts(p, perplexity_docs) for r, p in val_channels.items()}
    for step, ck in ckpt_dirs:
        hf_dir = Path(work) / arm / f"checkpoint-{step}"
        reconstruct_checkpoint(ck, meta_src, hf_dir)
        tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(hf_dir, local_files_only=True,
                                                     dtype=torch.bfloat16).to(device).eval()
        nparams = sum(p.numel() for p in model.parameters())
        ppl = {r: perplexity(model, tok, texts, device, max_ctx, add_eos=add_eos)
               for r, texts in val_sets.items()}
        toy_acc = run_generation_suite(model, tok, probes_toy, device, 16, max_ctx)
        elem_acc = run_generation_suite(model, tok, probes_elem, device, 24, max_ctx)
        rec = {"arm": arm, "step": step, "tokens": step * TOKENS_PER_STEP,
               "n_params": nparams, "perplexity": ppl,
               "toy_accuracy": toy_acc, "elemental_accuracy": elem_acc}
        results.append(rec)
        log(json.dumps({"arm": arm, "step": step, "ppl_raw": round(ppl["raw"]["perplexity"], 2),
                        "toy_mean": round(sum(toy_acc.values()) / len(toy_acc), 3)}))
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return results


def lm_eval_final(final_dirs, out_dir, tasks):
    """Run lm-eval-harness core suite on the two final HF model dirs.

    lm-eval's hf backend hard-imports transformers.AutoModelForVision2Seq at module load,
    which transformers 5.x removed -> ImportError. We only need text models, so we shim that
    attribute to the image-text-to-text class (or a dummy) before importing lm_eval, via a
    small bootstrap executed with `python -c`.
    """
    results = {}
    bootstrap = (
        "import transformers as t;"
        "a=getattr(t,'AutoModelForImageTextToText',None) or type('X',(),{});"
        "[setattr(t,n,a) for n in ('AutoModelForVision2Seq',) if not hasattr(t,n)];"
        "from lm_eval.__main__ import cli_evaluate; cli_evaluate()"
    )
    for arm, path in final_dirs.items():
        cmd = [sys.executable, "-c", bootstrap,
               "--model", "hf",
               "--model_args", f"pretrained={path},dtype=bfloat16",
               "--tasks", ",".join(tasks), "--batch_size", "16",
               "--output_path", str(Path(out_dir) / f"lm_eval_{arm}")]
        log(f"[lm_eval] {arm}: tasks={','.join(tasks)}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            log(f"[lm_eval] {arm} FAILED: {e}")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # Config comes from env vars (set by the launch script via the job's `environment`),
    # NOT SageMaker hyperparameters: the toolkit turns hyperparameters into `--key value`
    # pairs which clash with argparse store_true / nargs. Env vars sidestep all of that.
    def _env(name, default):
        return os.environ.get(name, default)

    # Per-checkpoint channel mounts (see launch_eval_job.py). Each checkpoint arrives at
    # its own /opt/ml/input/data/<channel>/ directory; validation renderings likewise.
    # SageMaker mounts every channel under /opt/ml/input/data/<channel>/.
    p.add_argument("--data-root", default=_env("SM_INPUT_DATA_ROOT", "/opt/ml/input/data"))
    p.add_argument("--out", default=_env("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    p.add_argument("--work", default="/tmp/hf_ckpts")
    p.add_argument("--max-ctx", type=int, default=int(_env("EVAL_MAX_CTX", "2048")))
    p.add_argument("--perplexity-docs", type=int, default=int(_env("EVAL_PPL_DOCS", "128")))
    p.add_argument("--toy-per-family", type=int, default=int(_env("EVAL_TOY_PER_FAMILY", "64")))
    p.add_argument("--elemental-per-family", type=int, default=int(_env("EVAL_ELEM_PER_FAMILY", "32")))
    p.add_argument("--lm-eval-tasks", nargs="+",
                   default=_env("EVAL_LM_TASKS",
                                "lambada_openai hellaswag arc_easy piqa winogrande openbookqa boolq").split())
    p.add_argument("--skip-lm-eval", action="store_true",
                   default=_env("EVAL_SKIP_LM", "0") == "1")
    p.add_argument("--only", choices=["raw", "sft_low"], default=(_env("EVAL_ONLY", "") or None),
                   help="debug: one arm only")
    args = p.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    # Probe suites generated in-job (same generators as the repo).
    sys.path.insert(0, "/opt/ml/code/src")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from instruction_pretraining import probes, elemental
    probes_toy = probes.generate(seed=2026, per_family=args.toy_per_family, demonstrations=4)
    probes_elem = elemental.generate(seed=2026, per_family=args.elemental_per_family, demonstrations=5)
    log(f"toy probes={len(probes_toy)} elemental probes={len(probes_elem)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_root)

    # Channel contents land directly in each channel dir (no checkpoint-* subdir), mapped
    # to the known step numbers (final = raw-10276 / sft-10021, plus the step-10000 ckpt).
    arm_ckpts = {
        "raw": [(10000, data / "raw_s10000"), (10276, data / "raw_final")],
        "sft_low": [(10000, data / "sft_s10000"), (10021, data / "sft_final")],
    }
    val_channels = {"raw": data / "val_raw", "sft_low": data / "val_sft_low",
                    "sft_high": data / "val_sft_high"}

    if args.only:
        arm_ckpts = {args.only: arm_ckpts[args.only]}

    all_results, final_dirs = [], {}
    skip_sweep = os.environ.get("EVAL_SKIP_SWEEP", "0") == "1"
    for arm, ckdirs in arm_ckpts.items():
        meta_src = ckdirs[-1][1]  # final checkpoint mount = metadata source (has config+tokenizer)
        add_eos = False  # training used add_eos_token=false
        if not skip_sweep:
            res = run_arm(arm, ckdirs, meta_src, args.work, val_channels, probes_toy, probes_elem,
                          device, args.max_ctx, args.perplexity_docs, add_eos)
            all_results.extend(res)
            (out / f"sweep_{arm}.json").write_text(json.dumps(res, indent=2))
            final_dirs[arm] = str(Path(args.work) / arm / f"checkpoint-{ckdirs[-1][0]}")
        else:
            # lm-eval only: just stage the final checkpoint HF dir, skip perplexity/probes.
            final_hf = Path(args.work) / arm / f"checkpoint-{ckdirs[-1][0]}"
            reconstruct_checkpoint(ckdirs[-1][1], meta_src, final_hf)
            final_dirs[arm] = str(final_hf)

    if all_results:
        (out / "sweep_all.json").write_text(json.dumps(all_results, indent=2))

    if not args.skip_lm_eval:
        try:
            lm_eval_final(final_dirs, out, args.lm_eval_tasks)
        except Exception as e:  # never let lm-eval kill the whole job
            log(f"[lm_eval] skipped due to error: {e}")
    log(f"Part B done -> {out}")


if __name__ == "__main__":
    main()
