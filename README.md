# Instruction pretraining and future learning

Research on how instruction-formatted pretraining affects subsequent supervised learning.

Start with the [research directions and annotated reading list](docs/research_directions.md). It contains 26 reference papers, four ranked project ideas, and a proposed first study.

## Experiments

| # | experiment | status | summary |
|---|---|---|---|
| 01 | [FineInstructions replication](experiments/01_fineinstructions_replication/) | complete (2026-11-20) | 135M Llama from scratch on 1B tokens per arm, 1× RTX 3090, evaluated with the paper's protocol on external benchmarks. At equal tokens, instruction-format pretraining beats raw-document pretraining on MixEval (+3.0 pts), MT-Bench-101 and AlpacaEval (59.1% LC win rate). Against pretrain → SFT the result is mixed: it wins AlpacaEval (55.8%) and loses MixEval (−2.9 pts). |
| 02 | [Learning trajectories](experiments/02_learning_trajectories/) | complete (2026-12-07) | Re-trains experiment 01's arms with 40 snapshots each (135M × 2 seeds, 480M × 1) and scores every snapshot on the Implicit Curriculum Hypothesis task suite (Liu et al. 2026). Instruction-format pretraining learns tasks in the same order as raw-document pretraining (ρ gap ≈ seed noise) but about 1.1–1.3× later, never earlier. |

Each experiment directory is self-contained: code, scripts, tests, a README with the full
training setup and findings, and the result files. Data and model checkpoints are not
committed; each README explains how to regenerate them.

## Layout

```
docs/                    research planning and literature review
experiments/NN_<name>/   one directory per experiment
```
