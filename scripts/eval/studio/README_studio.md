# SmolLM2-135M Studio eval bundle

Runs **all** evals for the 50B-token SmolLM2-135M models in a SageMaker Studio notebook,
**incrementally** — one checkpoint at a time, serving each with vLLM via your usual
`docker run` command, then tearing it down. Perplexity is **not** computed here (it's already
in MLflow / `trainer_state.json`).

## What it runs

| Suite | What | Which checkpoints | How it's served |
|---|---|---|---|
| `gen` | toy + elemental ICL, 0/2/4-shot slope, hand-authored instruction suite, repetition (greedy + sampled) | final only | vLLM `/v1/completions` |
| `sweep` | toy + elemental accuracy (the ICL-emergence curve) | ~5 sampled steps | vLLM `/v1/completions` |
| `lmeval` | lm-eval-harness core suite + `mmlu` | final only | vLLM `local-completions` |
| `ifeval` | lm-eval `ifeval` (0-shot, greedy, generative) | final only | vLLM `local-completions` |

## Setup (once)

```bash
unzip smollm2_studio_evals.zip -d ~/smollm2_evals
cd ~/smollm2_evals
pip install -r requirements.txt
# AWS creds: in Studio the execution role is used automatically. The checkpoints live in
# us-west-2; if your default region differs, export it so `aws s3 cp` finds them:
export AWS_DEFAULT_REGION=us-west-2
# sanity: you should see the final checkpoint's files (safetensors, config, tokenizer...)
aws s3 ls s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-runs/5a78ad3d-5c53-4a2b-9e7c-d59adc684b9d/checkpoints/checkpoint-186211/
```

Requirements: Docker available (your usual Studio setup), access to the vLLM image
`530615869953.dkr.ecr.us-east-2.amazonaws.com/nova-training-vllm:v0.32.0` (ECR login if needed:
`aws ecr get-login-password --region us-east-2 | docker login --username AWS --password-stdin 530615869953.dkr.ecr.us-east-2.amazonaws.com`).

## Run

**Smoke test first** (final ckpt only, tiny counts, skips lm-eval/ifeval — proves the
download → docker vLLM → score → teardown loop end-to-end in a few minutes):

```bash
python run_all_evals.py --arm sft_low --gpus 0,1 --port 8081 --smoke
```

**Full sft_low run** (finished model, checkpoint-186211) — use **all 8 GPUs** so the sweep
serves 8 checkpoints in parallel (one per GPU):

```bash
python run_all_evals.py --arm sft_low --gpus 0,1,2,3,4,5,6,7
```

(The sweep fans out across every GPU; the final-checkpoint gen/lm-eval/ifeval stage then runs
on the same pool. With `--tp N` the GPUs are grouped N-per-model, e.g. `--tp 2` → 4 parallel.)

**FULL sweep — the entire suite (gen greedy+sampled, lmeval incl. mmlu, ifeval) on ALL 187
checkpoints** (overnight-scale: ~6–9h, ~59GB download). Per-checkpoint outputs land in
`~/eval_out/sft_low/step-<N>/`; the ICL curve still accumulates in `icl_sweep.json`:

```bash
nohup python run_all_evals.py --arm sft_low --gpus 0,1,2,3,4,5,6,7 --full-sweep \
  > ~/eval_full_sweep.log 2>&1 &
tail -f ~/eval_full_sweep.log
```

(`--full-sweep` enumerates every `save_every` checkpoint — default 1000 — up to the final
step. Run under `nohup`/`tmux` so a disconnect doesn't kill the multi-hour job.)

**raw** — run the same way once it finishes training. It needs `--final-step` (its final
checkpoint number) since raw wasn't done when this bundle was built. You can serve it on
other GPUs/port **at the same time** as sft_low:

```bash
python run_all_evals.py --arm raw --gpus 2,3 --port 8082 --final-step <RAW_FINAL_STEP>
```

## Useful flags

- `--suites gen,sweep,lmeval,ifeval` — pick subsets (default all four).
- `--formats completion,chatml` — prompt formats (default BOTH). `chatml` wraps each prompt in the
  model's ChatML template (`<|im_start|>user…<|im_end|>\n<|im_start|>assistant\n`). For the gen
  suites the output file carries a `_{fmt}` suffix (e.g. `toy_greedy_chatml.json`); lm-eval writes
  to `lm_eval_{fmt}/`, `lm_eval_gen_{fmt}/`, `lm_eval_ifeval_{fmt}/`. NOTE: for the loglikelihood MC
  tasks (arc/mmlu/piqa/…) the `chatml` variant is a NON-STANDARD probe — it uses
  `local-chat-completions` + `--apply_chat_template`, so those numbers are NOT comparable to
  published completion-format MC scores; treat them as "how the model behaves in chat format".
- `--sweep-steps 20000,60000,100000,140000,186211` — checkpoints for the ICL-emergence curve.
- `--gpus 0` `--tp 1` — 135M fits on one GPU; `--tp` sets `OPTION_TENSOR_PARALLEL_SIZE`.
- `--toy-per-family 128 --elem-per-family 64` — probe counts (lower = faster).
- `--decodes greedy,sampled` — which decode presets for the gen suites.

### lm-eval task groups (expanded 2026-11-20)
- MC (loglikelihood, cheap): hellaswag, arc_easy, arc_challenge, piqa, winogrande, openbookqa,
  boolq, sciq, lambada_openai, **copa, social_iqa, commonsense_qa, logiqa, race, wsc273,
  truthfulqa_mc1, truthfulqa_mc2, pubmedqa** + mmlu → `lm_eval_{fmt}/`.
- Generative: **gsm8k, triviaqa** → `lm_eval_gen_{fmt}/`. (≈0 at 135M; cheap confirm-zero.)

### Resume (important)
Re-running the SAME command only computes what's MISSING. Per-artifact markers: each gen output
file and each lm-eval `_done` marker is checked; existing results are skipped (logged `[skip]`).
A checkpoint's container is only spun up if some requested (suite × format × task-group) artifact
is absent. So adding `chatml` or the new tasks to an already-evaluated sweep fills exactly those
gaps — no re-download, no re-tokenize, no recompute of the existing `completion` results.

## The exact vLLM command used

The driver shells out your command verbatim, parameterized only by model dir / GPUs / TP / port:

```bash
docker run --gpus '"device=<GPUS>"' -d --name <container> --network sagemaker --shm-size=16g \
  -v <model_dir>:/opt/ml/model \
  -e OPTION_MODEL=/opt/ml/model \
  -e OPTION_TENSOR_PARALLEL_SIZE=<TP> \
  -e OPTION_GPU_MEMORY_UTILIZATION=0.9 \
  -e OPTION_MAX_MODEL_LEN=8000 \
  -e OPTION_PORT=<PORT> \
  530615869953.dkr.ecr.us-east-2.amazonaws.com/nova-training-vllm:v0.32.0
```

Differences from your interactive snippet: `-d` detached + a `--name` (so the driver can
health-poll and tear down), and TP defaults to 1. **No `-p` host port binding** — SageMaker
Studio Docker forbids it, and none is needed: the kernel shares the host network namespace,
so the container's `OPTION_PORT` is reachable at `http://localhost:<port>` directly (exactly
how you hit it manually). `--vllm-host` overrides the host only if you ever need it.

`<model_dir>` is the downloaded checkpoint dir (e.g. `~/ckpts/sft_low-186211/`) with the
safetensors + config + tokenizer at the top level — the same layout as your
`models/raw/assets/architecture`, which becomes `/opt/ml/model` inside the container.

## Outputs

Everything lands under `~/eval_out/<arm>/`:
- `toy_{greedy,sampled}.json`, `toy_shots.json`, `elemental_{greedy,sampled}.json`,
  `instruct_{greedy,sampled}.json` — gen suites (with per-example results).
- `icl_sweep.json` — the ICL-emergence curve (accuracy vs checkpoint step).
- `lm_eval/` — lm-eval core + mmlu results (`results_*.json`, `samples_*.jsonl`).
- `lm_eval_ifeval/` — IFEval results.

**Copy `~/eval_out/` back** (download, or `aws s3 cp --recursive` to a bucket) and hand it over —
it feeds `scripts/eval/summarize.py` to regenerate the comparison report.

## Notes

- Only the ~314MB of loadable files per checkpoint are downloaded (safetensors + config +
  tokenizer + chat_template) — not the optimizer/rng/zero training shards.
- Each checkpoint is downloaded once and reused (`~/ckpts/<arm>-<step>/`); re-runs skip the copy.
- If vLLM doesn't come up in 15 min the driver prints the container log tail and stops.
