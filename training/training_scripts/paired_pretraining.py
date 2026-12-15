"""Paired-source data and checkpoint controls for Nova's CPT Trainer.

No optimizer/backward loop lives here: cpt.py still calls the Hugging Face Trainer.
Supports one raw pass for full runs and source-balanced cycling for smoke runs.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, SequentialSampler
from transformers import TrainerCallback, default_data_collator

from instruction_pretraining.common import checkpoint_steps, digest, file_hash, write_json
from instruction_pretraining.data import Corpus, training_schedule


class PairedTrainDataset(Dataset):
    def __init__(self, corpus, arm, context, budget, batch_tokens, seed, sampling="source_balanced"):
        self.corpus, self.arm, self.context = corpus, arm, context
        self.budget, self.batch_tokens = budget, batch_tokens
        self.sampling = sampling
        if arm not in corpus.arms or context <= 0 or budget <= 0 or batch_tokens <= 0 or batch_tokens % context:
            raise ValueError("Require a valid arm and positive budget/context/batch with batch_tokens divisible by context")
        self.rows = [row for row in corpus.rows if row["split"] == "train"]
        self.schedule = training_schedule(corpus, seed, sampling, budget, arm)
        self.steps = math.ceil(budget / batch_tokens)
        # Complete global batches prevent Accelerate from duplicating real examples.
        self.blocks = self.steps * (batch_tokens // context)
        if sampling == "source_balanced" and math.ceil(budget / context) < len(self.rows):
            raise ValueError("Budget cannot visit every training source; use a smaller paired pool")

    def __len__(self):
        return self.blocks

    def __getitem__(self, index):
        active = max(0, min(self.context, self.budget - index * self.context))
        if self.sampling in ("raw_once", "single_pass"):
            inputs = np.zeros(self.context, dtype=np.int64)
            labels = np.full(self.context, -100, dtype=np.int64)
            mask = np.zeros(self.context, dtype=np.int64)
            cursor = 0
            for row, offset, count in self.schedule.segments(index * self.context, active):
                info = row[self.arm]
                positions = np.arange(offset, offset + count)
                stream = self.corpus.streams[self.arm]
                # Predict each raw token exactly once (including EOS). At source
                # boundaries EOS is the predecessor. single_pass never cycles targets.
                inputs[cursor:cursor + count] = stream[info["offset"] + (positions - 1) % info["length"]]
                labels[cursor:cursor + count] = stream[info["offset"] + positions % info["length"]]
                mask[cursor:cursor + count] = 1
                cursor += count
            if not active:
                mask[0] = 1
        else:
            row, occurrence = self.schedule.at(index)
            inputs, labels, mask = self.corpus.block(row, self.arm, occurrence, self.context, active)
        # HF's causal-LM loss accepts explicit next-token targets. Passing shift_labels
        # avoids shifting twice; labels supplies Trainer's active-token denominator.
        return {"input_ids": inputs, "labels": labels, "shift_labels": labels.copy(), "attention_mask": mask}


class PairedEvalDataset(Dataset):
    def __init__(self, corpus, arm, context, limit):
        self.corpus, self.arm, self.context = corpus, arm, context
        self.rows = sorted((r for r in corpus.rows if r["split"] == "validation"),
                           key=lambda r: digest([2026, r["source_id"]]))[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        active = min(self.context, row[self.arm]["length"] - 1)
        inputs, labels, mask = self.corpus.block(row, self.arm, 0, self.context, active)
        return {"input_ids": inputs, "labels": labels, "shift_labels": labels.copy(), "attention_mask": mask}


class PairedSamplerMixin:
    def _get_train_sampler(self, train_dataset=None):
        # HF/Accelerate shards this ordered stream across workers. No custom loop.
        return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)


def prepare_paired_data(script_args, training_args):
    if script_args.sp_size != 1:
        raise ValueError("The paired SmolLM experiment uses data parallelism (sp_size=1)")
    if script_args.token_budget <= 0 and not (script_args.paired_sampling == "single_pass" and script_args.token_budget == 0):
        raise ValueError("Set a positive token_budget")
    if training_args.label_smoothing_factor or training_args.use_liger_kernel:
        raise ValueError("Paired shifted-target accounting requires no label smoothing or Liger loss")
    if training_args.dataloader_drop_last or training_args.auto_find_batch_size:
        raise ValueError("Use a fixed batch size and retain the final partial token batch")
    corpus = Corpus(script_args.paired_corpus_path)
    if script_args.paired_arm not in corpus.arms:
        raise ValueError(f"paired_arm must be one of {corpus.arms}")
    if script_args.paired_sampling == "single_pass" and script_args.token_budget == 0:
        script_args.token_budget = sum(r[script_args.paired_arm]["length"] for r in corpus.rows if r["split"] == "train")
    context = script_args.max_seq_length
    batch_tokens = context * training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * training_args.world_size
    dataset = PairedTrainDataset(corpus, script_args.paired_arm, context, script_args.token_budget,
                                 batch_tokens, training_args.data_seed if training_args.data_seed is not None else training_args.seed,
                                 script_args.paired_sampling)
    if training_args.max_steps not in (-1, dataset.steps):
        raise ValueError(f"max_steps must be -1 or the budget-derived {dataset.steps}")
    training_args.max_steps = dataset.steps
    training_args.remove_unused_columns = False  # Keep shift_labels for the model loss.
    training_args.label_names = ["labels"]
    training_args.average_tokens_across_devices = True
    training_args.save_total_limit = None
    training_args.save_only_model = False
    evals = {arm: PairedEvalDataset(corpus, arm, context, script_args.max_eval_sources) for arm in corpus.arms}
    return corpus, dataset, evals, default_data_collator


def initial_weights_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class CurriculumCheckpointCallback(TrainerCallback):
    """Ask Trainer to save checkpoints and annotate its native resumable artifacts."""
    def __init__(self, dataset, model, model_args, script_args, training_args):
        self.dataset, self.trainer = dataset, None
        self.save_steps = set(checkpoint_steps(dataset.steps))
        self.initial_hash = initial_weights_hash(model)
        parameters = sum(p.numel() for p in model.parameters())
        if script_args.expected_parameters and parameters != script_args.expected_parameters:
            raise ValueError(f"Parameter count {parameters} != expected {script_args.expected_parameters}")
        reference_budget = (dataset.corpus.manifest.get("selection", {}).get("token_budget")
                            if dataset.sampling == "single_pass" else dataset.budget)
        if script_args.tokens_per_parameter and reference_budget != script_args.tokens_per_parameter * parameters:
            raise ValueError(f"Token budget must equal {script_args.tokens_per_parameter} × {parameters} parameters")
        training_config = training_args.to_dict()
        for key in ("output_dir", "logging_dir", "run_name", "local_rank"):
            training_config.pop(key, None)
        config = {"context_length": dataset.context, "seed": training_args.seed,
                  "model": model_args.model_name_or_path, "model_revision": model_args.model_revision,
                  "initialize_from_scratch": script_args.initialize_from_scratch,
                  "training_arguments": training_config, "model_arguments": asdict(model_args)}
        if dataset.sampling != "source_balanced":
            config["paired_sampling"] = dataset.sampling
        self.run_info = {"identity": {"config": config, "arm": dataset.arm, "parameters": parameters,
                         "world_size": training_args.world_size, "token_budget": dataset.budget,
                         "corpus": dataset.corpus.manifest["fingerprint"]},
                         "initial_weights_sha256": self.initial_hash, "steps": dataset.steps,
                         "checkpoint_steps": sorted(self.save_steps), "trainer": "Nova CPT / Hugging Face Trainer"}
        output = Path(training_args.output_dir)
        if training_args.should_save and (output / "run.json").exists():
            self.validate_resume(output)
        if training_args.should_save:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "run.json", self.run_info)

    def validate_resume(self, path):
        saved = json.loads((Path(path) / "run.json").read_text())
        if saved["identity"] != self.run_info["identity"]:
            raise ValueError("Resume config/corpus/arm does not match this paired experiment")
        self.run_info["initial_weights_sha256"] = saved["initial_weights_sha256"]

    def _annotate(self, args, state):
        if not args.should_save:
            return
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        tokens = min(state.global_step * self.dataset.batch_tokens, self.dataset.budget)
        write_json(checkpoint / "run.json", self.run_info)
        write_json(checkpoint / "progress.json", {"step": state.global_step, "tokens": tokens,
                   "exposure": self.dataset.schedule.exposure(tokens, self.dataset.context)})
        write_json(checkpoint / "complete.json", {"step": state.global_step, "files": {
            name: file_hash(checkpoint / name) for name in ("model.safetensors", "run.json", "progress.json", "trainer_state.json")}})

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step == 0:
            # Called after Trainer/DeepSpeed initializes optimizer and scheduler.
            # All ranks participate, as required by DeepSpeed checkpoint saving.
            self.trainer._save_checkpoint(self.trainer.model, trial=None)
            self._annotate(args, state)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.save_steps
        control.should_evaluate = bool(self.trainer.eval_dataset) and state.global_step in self.save_steps
        return control

    def on_save(self, args, state, control, **kwargs):
        self._annotate(args, state)
        return control
