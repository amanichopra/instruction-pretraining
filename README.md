# SLLM Final Project: Is There Really a Difference Between Pretraining, CPT, and SFT?

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team

- **Team ID:** T15
- **Theme:** own theme: instruction data across training stages (pretraining vs. CPT vs. SFT)
- **Members:**
  - Aman Chopra (ac5140, GitHub: [@amanichopra](https://github.com/amanichopra))
  - Anshul Sadh-Gauri (as7798, GitHub: [@Anshsg13](https://github.com/Anshsg13))
  - Egor Petrov (ep3349, GitHub: [@modernTalker](https://github.com/modernTalker))

### Contribution statements

- **Aman Chopra:** Built the paired 50B-token raw and SFT corpus; trained the Raw-Text and SFT Pretraining models at 135M, 360M and 1.7B on SageMaker; ran the lm-evaluation-harness, in-context and IFEval sweeps and built the results dashboard (`src/instruction_pretraining/`, `training/`, `scripts/eval/`, `docs/eval_report.md`).
- **Anshul Sadh-Gauri:** Ran the single-GPU replication with the Raw-Text, SFT and CPT arms, the paper-protocol judged benchmarks (also on the 50B-token models), the exact-scored benchmark suite and the Implicit Curriculum study (`experiments/01_` to `04_`).
- **Egor Petrov:** Ran a companion study of ChatML pretraining with an answer-only loss and per-example attention isolation, evaluated in plain and chat format with paired confidence intervals and training snapshots (`exp02_pt_vs_sft`).

## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/amanichopra/instruction-pretraining |
| Final paper | [`deliverables/T15_SLLM_Final_Paper.pdf`](deliverables/T15_SLLM_Final_Paper.pdf) |
| Final presentation | [`deliverables/T15_SLLM_Final_Presentation.pptx`](deliverables/T15_SLLM_Final_Presentation.pptx) |
| Experiment tracking | per-checkpoint dashboards in [`docs/`](docs/) (`eval_progression_*.html`); MLflow on SageMaker is private |

---

## 1. Theme and questions

Recent work pretrains language models directly on instruction-answer pairs and reports that this beats pretraining on raw text. Pretraining is where almost all training compute is spent, and synthetic instruction data now exists at pretraining scale, so the split between raw and instruction tokens is a compute-allocation choice. We ask: (Q1) does SFT-format pretraining match raw-text pretraining on benchmarks, as FineInstructions reports, and (Q2) do skills emerge in the same order and at the same rate under the two formats?

**Changes since the proposal:** The proposal (*Stage-Dependent Instruction Data*) planned to compare schedules that vary the share of instruction data during pretraining (static mixtures, raw→instruction, instruction→raw, gradual shift) on Qwen3-0.6B with FineWeb-Edu. We narrowed the scope to the two ends of that design, pure raw text and pure SFT-format data, plus one raw→instruction schedule (the CPT arm), because a schedule is only worth optimising if the published advantage of instruction-format pretraining holds beyond the benchmarks it was reported on. We also moved to SmolLM2 architectures and the released FineInstructions-Nemotron corpus, which already pairs each raw document with its instruction rewrite. Mixture and schedule sweeps are future work.

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Instruction data as a pretraining signal | Raw text does not teach a model to answer; instruction data now exists at pretraining scale | T5, FLAN, Flan Collection, Instruction Pre-Training, FineInstructions |
| Stage-wise adaptation | Adapting a pretrained model to a domain or to instructions | Don't Stop Pretraining (CPT), InstructGPT, LIMA |
| Unified training | Whether the stages are separate algorithms at all | Training Foundation Models with a Single Algorithm |
| Learning dynamics | When abilities appear during training | Pythia, Emergent Abilities, "Mirage", Implicit Curriculum Hypothesis |
| Budgets and corpora | How many tokens a model needs, and which | Chinchilla, Nemotron-CC, SmolLM2 |

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: Raw-Text Pretraining | conventional pretraining | reference point: the source documents as plain text | document + end-of-text token; trained in both setups below |
| SFT Pretraining, FineInstructions template | instruction data as a pretraining signal | the published method in its own `Instruction:/Answer:` format | `experiments/01_fineinstructions_replication` (135M, 1B tokens) |
| SFT Pretraining, ChatML | instruction data as a pretraining signal | the chat format used in post-training; isolates presentation at three sizes | `training/training_scripts/pretrain.py` (135M, 360M, 1.7B; 50B tokens) |
| CPT (raw → instruction) | stage-wise adaptation | the classic pipeline: instruction data enters late, for 5% of the budget | `experiments/01_fineinstructions_replication` (continues the baseline for 50M tokens) |

Within a setup, the baseline and the methods share documents, tokenizer, architecture, initialization, optimizer and schedule. There are two setups:

| | Controlled runs (1B tokens) | Scale runs (50B tokens) |
| --- | --- | --- |
| **Model** | SmolLM2-135M architecture from scratch, bf16 | SmolLM2 135M / 360M / 1.7B architectures from scratch, bf16 |
| **Data** | FineInstructions-Nemotron, 12 shards, judge score ≥ 4: 2.1M documents, 4.6M pairs | FineInstructions-Nemotron, 1,682 shards, 57.3M documents; 50.0B raw vs. 48.8B SFT tokens |
| **Software** | PyTorch single-GPU trainer (`experiments/01_.../requirements.txt`) | Accelerate + DeepSpeed ZeRO-2; vLLM 0.34 and lm-evaluation-harness for evaluation |
| **Hardware** | 1 × RTX 3090 per arm | SageMaker `p5en.48xlarge`, 8 × H200 per node (360M SFT run: 2 nodes) |
| **Fixed settings** | 1,024-token windows, 131k-token batches, AdamW, peak LR 1.5e-3, 2% warmup, cosine to 10% | packed sequences up to 8,192 tokens (360M, 1.7B), global batch 262k to 1.05M tokens, AdamW (0.9, 0.95), wd 0.1, peak LR 6e-4, warmup-stable-decay |
| **Samples and seeds** | full test splits; paired 95% bootstrap CIs over items; one seed for benchmark arms, two seeds (plus a 481M variant) for trajectories | one seed per arm (init 42, data 1729), no CIs; 24 to 191 checkpoints evaluated per run |
| **Metrics** | MixEval, MT-Bench-101, AlpacaEval 2.0 (LLM judge); log-likelihood and generative multiple choice; BLiMP; ElementalTask trajectories | core-7 log-likelihood accuracy, LAMBADA, MMLU, toy in-context tasks, string transformations, instruction suite, TriviaQA, GSM8K, IFEval, in plain and ChatML prompts |
| **Compute used** | about 7.2 GPU-hours per arm; about 1 GPU-hour per model for the exact-scored suite; about $30 of judge API usage | GPU-hours of the SageMaker runs are not recorded in this repository |

Dataset and model licences: we train on the public FineInstructions-Nemotron release (built on Nemotron-CC) and use the SmolLM2 architectures and tokenizer; see their Hugging Face cards for licence terms. This repository does not redistribute data or checkpoints.

## 4. Results

Controlled runs (135M, 1B tokens, each model in its training format):

| Method | MixEval Std (%) | MT-Bench-101 (1-10) | Log-lik. suite mean, 9 tasks (%) | BLiMP (%) | Source |
| --- | --- | --- | --- | --- | --- |
| Baseline: Raw-Text PT | 20.1 | 1.18 | 39.1 | 78.9 | `experiments/01_`, `04_` results |
| SFT PT (FineInstructions template) | 29.7 | 1.40 | 39.2 | 75.7 | same |
| CPT (raw + 50M instruction tokens) | 31.4 | 1.36 | 39.6 | 79.3 | same |

Scale runs (50B tokens, final checkpoint, greedy):

| Method | Size | Core-7, plain prompts (%) | Toy ICL, plain (%) | Instruction suite, ChatML (%) | Source |
| --- | --- | --- | --- | --- | --- |
| Baseline: Raw-Text PT | 135M / 360M / 1.7B | 53.3 / 57.0 / 63.8 | 37.2 / 36.2 / 38.6 | 13.3 / 53.3 / 23.3 | results dashboard |
| SFT PT (ChatML) | 135M / 360M / 1.7B | 52.2 / 32.4 / 36.8 | 38.2 / 1.1 / 20.6 | 43.3 / 43.3 / 60.0 | results dashboard |

**How we measured:** Controlled runs: full test splits, greedy decoding, differences paired over items with 95% bootstrap intervals; a difference whose interval contains zero counts as no measurable difference. SFT PT minus Raw-Text PT on MixEval Standard is +9.6 [+8.2, +11.1]; on the log-likelihood suite mean it is +0.0. Scale runs: one seed per arm and no intervals, so only gaps far larger than checkpoint-to-checkpoint variation are interpreted.

**Quality check:** (i) both corpora come from the same documents in the same order with token budgets within 2.5%, and a sampled audit confirmed token counts and ChatML structure (it also found answers that contradict their source); (ii) wherever a benchmark allows, both models are also given the same prompt, to separate format from model; (iii) judged benchmarks were re-scored with a second judge, which changed the size of the gain but not its sign; (iv) generations were read for every benchmark family.

**Compared with the papers:**

| Claim | Paper reports | We measured (135M: 1B / 50B tokens) | Why they agree or differ |
| --- | --- | --- | --- |
| FineInstructions > raw, MixEval Standard | +9.0 (1.8B, 300B tokens) | +9.6 / +11.2 | agrees: the judged gain reproduces at small scale |
| FineInstructions > raw, MT-Bench-101 | +0.4 | +0.23 / +0.26 | agrees in direction |
| FineInstructions preferred, AlpacaEval LC | 63.6% | 59.1% / 54.1% | agrees in direction |
| FineInstructions ≥ raw on standard benchmarks | not reported | tie at 135M; 25 to 27 points behind at 360M and 1.7B (plain text) | not tested by the paper; these benchmarks score plain-text continuations |
| Implicit Curriculum: same order of skills | ρ = 0.81 across 45 pairs of models | ρ = 0.93 across formats | agrees, and extends to a change of data format |
| Implicit Curriculum: parts before composites | 54 of 76 composites | 44% of pairs violate it (chance 43%) | not reproduced at 135M, where exact match is near the floor |

**Main finding:** The FineInstructions result reproduces on its own LLM-judged benchmarks (MixEval Standard +9.6 to +11.2 points at 135M), but on plain-text benchmarks SFT pretraining ties at 135M and ends 25 to 27 points behind at 360M and 1.7B. Much of the gap is format specialisation: each model performs in the format it was trained on, and a 5% CPT stage recovers most of the judged gain.

## 5. Discussion

- **Benchmarks choose the winner.** Raw-format evaluation favours the raw-text model, SFT-format evaluation favours the SFT model, and own-format evaluation depends on whether the scoring rule accepts a sentence where a token was expected.
- **SFT pretraining peaks, then declines on plain text.** At 360M and 1.7B its core-7 score peaks after 6% and 16% of training and then falls; at 135M the two arms stay together, which we do not yet understand.
- **Current metrics under-represent the SFT model.** It answers in sentences that exact match rejects, and IFEval's rule checks can accept degenerate text; this is a qualitative finding.
- **Stage matters.** A short CPT stage gives most of the judged gain while keeping raw-text perplexity and grammar, but it overfits answer style.
- **Limits.** One seed and no intervals at 50B tokens; log-likelihood benchmarks cannot be run in ChatML; the 1B-token runs are under-trained; judged scores depend on proprietary judges; the training data is synthetic. We study only pure raw and pure SFT data; varying their proportion and post-training each model are the next steps.

## 6. Repository layout

```
.
├── README.md
├── LICENSE
├── pyproject.toml              # dependencies of the 50B-token pipeline (pinned in the "training" extra)
├── src/instruction_pretraining/  # corpus builder and probe suites
├── training/                   # SageMaker training scripts, recipes and launch notebooks
├── scripts/                    # evaluation sweep (scripts/eval/), job management
├── docs/                       # data and training guides, evaluation reports, dashboards
├── experiments/                # controlled 1B-token studies
│   ├── 01_fineinstructions_replication/
│   ├── 02_learning_trajectories/
│   ├── 03_fineinstructions_benchmarks_aman_models/
│   └── 04_benchmark_suite/
├── paper/                      # LaTeX source of the ICML-format version of the paper
├── tests/
└── deliverables/               # final paper PDF and slides
```

## 7. How to reproduce

The controlled 1B-token study reproduces the main finding on one 24 GB GPU. It lives in `experiments/`.

```bash
git clone https://github.com/amanichopra/instruction-pretraining.git
cd instruction-pretraining
cd experiments/01_fineinstructions_replication
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements.txt
python3 src/data/download.py --train-shards 12 --start 0 --val-shards 2732   # data is not committed (~12 GB)
```

Build the two token-matched corpora and train the three arms (see the experiment README for the exact shard arguments):

```bash
TOKENS=1000000000 bash scripts/run_experiments.sh
```

**Requirements:** Python 3.10+, CUDA 12.x, GPU with at least 24 GB.

**Main result:** the exact-scored comparison of the three arms takes about one hour per model on one RTX 3090 (training each arm takes about 7.2 hours):

```bash
cd experiments/04_benchmark_suite && bash scripts/exp04_eval_existing.sh && python src/analysis/exp04_compare.py
```

The judged benchmarks (MixEval, MT-Bench-101, AlpacaEval) need an OpenAI API key; see `experiments/01_fineinstructions_replication/README.md`. The learning-trajectory study is in `experiments/02_learning_trajectories/`.

50B-token runs (SageMaker): build the matched corpora, train with the launch notebook, then run the evaluation sweep.

```bash
python -m pip install -e '.[data]'
build-corpus --output /path/to/large-disk/corpus-50b --workers 8 --tokenizer-threads 2
```

Train with [`training/run_pretrain_job.ipynb`](training/run_pretrain_job.ipynb) (see [`docs/jsonl_pretraining.md`](docs/jsonl_pretraining.md) and [`docs/data_preparation.md`](docs/data_preparation.md)), then evaluate every checkpoint:

```bash
python scripts/eval/studio/run_all_evals.py --arm sft_low --gpus 0,1,2,3,4,5,6,7 --full-sweep
```

**Large files and checkpoints:** checkpoints are stored in the team's S3 bucket and are not public; training data is downloaded from the public FineInstructions-Nemotron release.

## 8. AI tool use

| Tool | What we used it for | Where | How we checked it |
| --- | --- | --- | --- |
| Claude (Anthropic), as a coding assistant | writing and debugging training, evaluation and analysis code; running experiments; summarising results; drafting and editing the paper and this README | `src/`, `training/`, `scripts/`, `experiments/`, the paper | the authors checked experiments, numbers and claims; paper numbers were traced back to result files and the dashboard data, and quoted generations to the stored outputs |
| OpenAI `gpt-5.4-mini`, `gpt-4o` | LLM judges for MixEval, MT-Bench-101 and AlpacaEval (evaluation instruments, not authoring) | `experiments/01_`, `03_` | re-judged the same generations with a second judge |

## 9. License and citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{t152026sllm,
  title  = {Is There Really a Difference Between Pretraining, CPT, and SFT?},
  author = {Chopra, Aman and Sadh-Gauri, Anshul and Petrov, Egor},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/amanichopra/instruction-pretraining}
}
```
