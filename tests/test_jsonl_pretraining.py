import json
import math
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainingArguments
from trl import ModelConfig

import pretrain


def test_token_policy_and_packing_preserve_formatted_text(chat_corpus):
    tokenizer = AutoTokenizer.from_pretrained(chat_corpus / "assets/tokenizer")
    text = "<|im_start|>user\n" + "long prompt " * 20 + "<|im_end|>\n<|im_start|>assistant\nanswer<|im_end|>\n"
    expected = tokenizer.encode(text, add_special_tokens=False)
    result = pretrain.batched_tokenize({"text": [text], "token_count": [len(expected)]}, tokenizer,
                                      add_bos_token=False, add_eos_token=False, validate_token_counts=True)
    assert result["input_ids"] == [expected]
    packed = pretrain.pack_without_loss(Dataset.from_dict(result), 32, "wrapped")
    assert [t for row in packed for t in row["input_ids"]] == expected
    with pytest.raises(ValueError, match="discarded"):
        pretrain.pack_without_loss(Dataset.from_dict(result), 32, "bfd")
    with pytest.raises(ValueError, match="Token count changed"):
        pretrain.batched_tokenize({"text": [text], "token_count": [len(expected)]}, tokenizer,
                                  add_bos_token=False, add_eos_token=True, validate_token_counts=True)


def test_random_initialization_is_identical_and_never_loads_weights(chat_corpus, tmp_path, monkeypatch):
    model_args = ModelConfig(model_name_or_path=str(chat_corpus / "assets/architecture"), dtype="float32", attn_implementation="sdpa")
    script = pretrain.ScriptArguments(train_dataset_path="unused", sp_size=1, dp_size=1, initialize_from_scratch=True)
    training = TrainingArguments(output_dir=str(tmp_path / "run"), use_cpu=True, report_to=[], seed=42)
    def forbidden(*args, **kwargs):
        raise AssertionError("Must not load pretrained weights")
    monkeypatch.setattr(pretrain.AutoModelForCausalLM, "from_pretrained", forbidden)
    first = pretrain.load_pretraining_model(model_args.model_name_or_path, model_args, script, training)
    torch.rand(100)
    second = pretrain.load_pretraining_model(model_args.model_name_or_path, model_args, script, training)
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
    script.expected_parameters = 1
    with pytest.raises(ValueError, match="Parameter count changed"):
        pretrain.load_pretraining_model(model_args.model_name_or_path, model_args, script, training)


@pytest.mark.parametrize("arm", ["raw", "sft_low"])
def test_jsonl_trainer_one_epoch(chat_corpus, tmp_path, monkeypatch, arm):
    torch.set_num_threads(1)
    out = chat_corpus
    manifest = json.loads((out / "manifest.json").read_text())
    model = ModelConfig(model_name_or_path=str(out / "assets/architecture"), dtype="float32", attn_implementation="sdpa")
    script = pretrain.ScriptArguments(train_dataset_path=str(out / arm / "train"), sp_size=1, dp_size=1,
        tokenizer_name_or_path=str(out / "assets/tokenizer"), initialize_from_scratch=True,
        add_bos_token=False, add_eos_token=False, validate_token_counts=True,
        expected_train_tokens=manifest["tokens"]["train"][arm], max_seq_length=32, packing_strategy="wrapped",
        padding_free=False, dataset_num_proc=1,
        eval_dataset_paths=json.dumps({"validation": str(out / arm / "validation")}))
    run = tmp_path / "run"
    args = TrainingArguments(output_dir=str(run), use_cpu=True, per_device_train_batch_size=2,
        per_device_eval_batch_size=2, num_train_epochs=1, max_steps=-1, learning_rate=0.001,
        report_to=[], save_steps=1, eval_strategy="steps", eval_steps=1000, logging_steps=1,
        dataloader_pin_memory=False, disable_tqdm=True, seed=42)
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path / "model-export"))
    def forbidden(*args, **kwargs):
        raise AssertionError("Must not load pretrained weights")
    monkeypatch.setattr(pretrain.AutoModelForCausalLM, "from_pretrained", forbidden)
    pretrain.train_function(model, script, args)
    state = json.loads((run / "trainer_state.json").read_text())
    assert state["epoch"] == 1.0
    assert any("loss" in row and math.isfinite(row["loss"]) for row in state["log_history"])
    assert any("eval_validation_loss" in row for row in state["log_history"])
    assert list((tmp_path / "model-export").rglob("model.safetensors"))
    assert state["global_step"] == math.ceil(math.ceil(manifest["tokens"]["train"][arm] / 32) / 2)


def test_wsd_uses_actual_optimizer_steps(chat_corpus, tmp_path):
    args = TrainingArguments(output_dir=str(tmp_path / "wsd"), use_cpu=True, report_to=[],
        learning_rate=6e-4, warmup_steps=0.02, lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"decay_ratio": 0.2, "min_lr_ratio": 0.1, "decay_type": "cosine"})
    model = pretrain.AutoModelForCausalLM.from_config(
        pretrain.AutoConfig.from_pretrained(chat_corpus / "assets/architecture"))
    trainer = pretrain.PretrainingTrainer(model=model, args=args)
    trainer.create_optimizer()
    scheduler = trainer.create_scheduler(num_training_steps=100)
    factor = scheduler.lr_lambdas[0]
    assert [factor(i) for i in (0, 2, 79, 80, 90, 100)] == pytest.approx([0.1, 1, 1, 1, 0.55, 0.1])
    assert args.lr_scheduler_kwargs["num_decay_steps"] == 20
    assert "decay_ratio" not in args.lr_scheduler_kwargs
    assert "warmup_ratio" not in args.lr_scheduler_kwargs
    assert args.get_warmup_steps(100) == 2


def test_fa4_request_rejects_backend_fallback(chat_corpus, tmp_path, monkeypatch):
    from types import SimpleNamespace
    model_args = ModelConfig(model_name_or_path=str(chat_corpus / "assets/architecture"),
                             dtype="bfloat16", attn_implementation="flash_attention_4")
    script = pretrain.ScriptArguments(train_dataset_path="unused", sp_size=1, dp_size=1, initialize_from_scratch=True)
    args = TrainingArguments(output_dir=str(tmp_path / "fa4"), use_cpu=True, report_to=[])
    monkeypatch.setattr(pretrain.AutoModelForCausalLM, "from_config",
                        lambda *a, **k: SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
    with pytest.raises(ValueError, match="different backend"):
        pretrain.load_pretraining_model(model_args.model_name_or_path, model_args, script, args)


def test_jsonl_notebooks_and_generated_recipes(chat_corpus, tmp_path):
    import io
    from types import SimpleNamespace
    import yaml
    from trl import TrlParser
    from instruction_pretraining.sagemaker_corpus import validate_jsonl_manifest
    exported = json.loads((chat_corpus / "manifest.json").read_text())
    target = exported["selection"]["token_budget"]
    assert validate_jsonl_manifest(exported, target, exported["model"], "local") == exported["tokens"]["train"]
    root = Path(__file__).resolve().parents[1]
    for name in ("run_pretrain_job",):
        notebook = json.loads((root / f"training/{name}.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), name, "exec")
    code = next("".join(c["source"]) for c in notebook["cells"]
                if c["cell_type"] == "code" and "def read_export_manifest" in "".join(c["source"]))
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    cloud = SimpleNamespace(client=lambda _: SimpleNamespace(get_object=lambda **_: {"Body": io.BytesIO(json.dumps(exported).encode())}))
    values = dict(json=json, yaml=yaml, boto_sess=cloud, JSONL_S3_URI="s3://test/export",
        validate_jsonl_manifest=validate_jsonl_manifest, RAW_TARGET=target, MODEL_NAME=exported["model"], MODEL_REVISION="local",
        ARMS=tuple(exported["arms"]), NUM_MACHINES=1, TRAINING_INSTANCE_TYPE="ml.p5en.48xlarge", NUM_GPUS=8,
        TRAINING_SCRIPTS=scripts, EXPECTED_PARAMETERS=134515008, MAX_SEQ_LENGTH=2048, PER_DEVICE_BATCH_SIZE=4,
        GRADIENT_ACCUMULATION_STEPS=2, LEARNING_RATE=0.0006, TRAINING_SEED=42, DATA_SEED=1729)
    exec(code, values)
    for arm, filename in values["CONFIG_FILES"].items():
        recipe = yaml.safe_load((scripts / "recipes" / filename).read_text())
        assert "warmup_ratio" not in recipe
        assert recipe["warmup_steps"] == 0.02
        recipe.update(use_cpu=True, bf16=False, report_to=[])
        parser_recipe = tmp_path / f"parse-{arm}.yaml"
        parser_recipe.write_text(yaml.safe_dump(recipe))
        _, script, training = TrlParser((ModelConfig, pretrain.ScriptArguments, TrainingArguments)).parse_args_and_config(
            args=["--config", str(parser_recipe)])
        assert script.initialize_from_scratch and not script.add_bos_token and not script.add_eos_token
        assert script.expected_train_tokens == exported["tokens"]["train"][arm]
        assert training.num_train_epochs == 1 and training.max_steps == -1
        assert training.get_warmup_steps(100) == 2
        assert not any(k.startswith("paired_") for k in recipe)
        # The container's newer Transformers removes the deprecated alias.
        if "warmup_ratio" not in TrainingArguments.__dataclass_fields__:
            recipe["warmup_ratio"] = recipe.pop("warmup_steps")
            parser_recipe.write_text(yaml.safe_dump(recipe))
            with pytest.raises(ValueError, match="Unknown arguments.*warmup_ratio"):
                TrlParser((ModelConfig, pretrain.ScriptArguments, TrainingArguments)).parse_args_and_config(
                    args=["--config", str(parser_recipe)])
