"""Integration checks for the copied Nova CPT / HF Trainer workflow."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, TrainingArguments
from trl import ModelConfig, TrlParser

import cpt
from paired_pretraining import PairedTrainDataset, prepare_paired_data
from instruction_pretraining.data import Corpus


def train_arguments(config_path, corpus_path, output, world=1):
    config = json.loads(Path(config_path).read_text())
    model = ModelConfig(model_name_or_path=config["model"], model_revision="main", dtype="float32", attn_implementation="sdpa")
    script = cpt.ScriptArguments(train_dataset_path=str(corpus_path), sp_size=1, dp_size=world,
        initialize_from_scratch=True, paired_corpus_path=str(corpus_path), paired_arm="raw",
        paired_sampling=config.get("paired_sampling", "source_balanced"),
        token_budget=config["token_budget"], max_seq_length=8, max_eval_sources=2)
    args = TrainingArguments(output_dir=str(output), use_cpu=True, ddp_backend="gloo" if world > 1 else None, per_device_train_batch_size=2,
        per_device_eval_batch_size=2, gradient_accumulation_steps=4 // world,
        max_steps=-1, learning_rate=0.001, lr_scheduler_type="cosine", warmup_steps=1,
        adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.1, max_grad_norm=1.0,
        seed=42, data_seed=17, eval_strategy="steps", eval_steps=1,
        save_strategy="steps", save_steps=1, logging_steps=1, report_to=[],
        dataloader_num_workers=0, dataloader_pin_memory=False, disable_tqdm=True)
    return model, script, args


def test_paired_targets_and_global_budget(experiment):
    root, corpus_path, config = experiment
    corpus = Corpus(corpus_path)
    dataset = PairedTrainDataset(corpus, "raw", 8, 165, 64, 17)
    assert len(dataset) == 24  # three full global batches; only 165 real targets
    assert sum((dataset[i]["labels"] != -100).sum() for i in range(len(dataset))) == 165
    for index in range(len(dataset)):
        row, occurrence = dataset.schedule.at(index)
        active = max(0, min(8, 165-index*8))
        expected = corpus.block(row, "raw", occurrence, 8, active)
        np.testing.assert_array_equal(dataset[index]["input_ids"], expected[0])
        np.testing.assert_array_equal(dataset[index]["shift_labels"], expected[1])
    model_args, script, args = train_arguments(config, corpus_path, root / "prepare")
    _, _, _, collator = prepare_paired_data(script, args)
    model = AutoModelForCausalLM.from_config(
        __import__('transformers').AutoConfig.from_pretrained(model_args.model_name_or_path), dtype=torch.float32)
    batch = collator([dataset[20], dataset[21]])  # final partial block and fully masked dummy
    output = model(**batch, num_items_in_batch=(batch["labels"] != -100).sum())
    expected_loss = torch.nn.functional.cross_entropy(output.logits.float().flatten(0,1), batch["labels"].flatten(), ignore_index=-100)
    torch.testing.assert_close(output.loss, expected_loss)
    assert args.max_steps == 3
    assert args.average_tokens_across_devices and not args.remove_unused_columns


def test_parameter_ratio_is_enforced(experiment, tmp_path):
    from transformers import AutoConfig
    from paired_pretraining import CurriculumCheckpointCallback
    _, corpus, config = experiment
    model_args, script, args = train_arguments(config, corpus, tmp_path / "ratio-check")
    _, dataset, _, _ = prepare_paired_data(script, args)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_args.model_name_or_path))
    script.tokens_per_parameter = 20
    with pytest.raises(ValueError, match="Token budget must equal 20"):
        CurriculumCheckpointCallback(dataset, model, model_args, script, args)
    assert not (tmp_path / "ratio-check" / "run.json").exists()


@pytest.mark.parametrize("fixture_name", ["experiment", "raw_once_experiment", "bracket_experiment"])
def test_native_trainer_training_resume_and_evaluator(fixture_name, request, monkeypatch):
    from safetensors.torch import load_file
    from instruction_pretraining.evaluate import evaluate
    torch.set_num_threads(1)
    root, corpus, config = request.getfixturevalue(fixture_name)
    full, resumed = root / "hf-full", root / "hf-resumed"
    monkeypatch.setenv("SM_MODEL_DIR", str(root / "hf-export"))
    cpt.train_function(*train_arguments(config, corpus, full))
    history = json.loads((full / "checkpoint-3/trainer_state.json").read_text())["log_history"]
    assert any("loss" in item and "processed_training_tokens" in item for item in history)
    progress = json.loads((full / "checkpoint-3/progress.json").read_text())
    expected_tokens = 164 if fixture_name == "bracket_experiment" else 165
    assert progress["tokens"] == progress["exposure"]["allocated_tokens"] == expected_tokens
    for step in (0,1,2,3):
        path=full / f"checkpoint-{step}"
        assert (path / "trainer_state.json").is_file()
        assert (path / "optimizer.pt").is_file()
        assert (path / "complete.json").is_file()
    resumed.mkdir()
    shutil.copytree(full / "checkpoint-1", resumed / "checkpoint-1")
    cpt.train_function(*train_arguments(config, corpus, resumed))
    a,b=[load_file(str(p / "checkpoint-3/model.safetensors")) for p in (full,resumed)]
    for key in a:
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    sft = root / "hf-sft"
    model_args, script_args, training_args = train_arguments(config, corpus, sft)
    script_args.paired_arm = "sft_low" if fixture_name == "bracket_experiment" else "sft"
    cpt.train_function(model_args, script_args, training_args)
    for field in ("initial_weights_sha256",):
        assert json.loads((full / "run.json").read_text())[field] == json.loads((sft / "run.json").read_text())[field]
    sft_progress = json.loads((sft / "checkpoint-3/progress.json").read_text())
    if fixture_name == "bracket_experiment":
        assert sft_progress["tokens"] == 156
        assert progress["exposure"]["source_order_hash"] == sft_progress["exposure"]["source_order_hash"]
        assert sft_progress["exposure"]["completed_sources"] == progress["exposure"]["completed_sources"] == 4
    else:
        assert progress["exposure"] == sft_progress["exposure"]
    probes = root / "hf-probes.jsonl"
    probes.write_text(json.dumps({"id": "one", "family": "lookup", "prompt": "Question: 1 Answer:", "answers": ["1"]}) + "\n")
    evaluate(__import__('types').SimpleNamespace(corpus=str(corpus),checkpoints=str(full),output=str(root/'hf-eval'),
        probes=str(probes),max_sources=2,max_new_tokens=1,seed=2026,device='cpu'))
    assert (root/'hf-eval/checkpoint-0/metrics.json').is_file()
    from instruction_pretraining.curriculum import summarize
    assert len(summarize(root/'hf-eval')['families']['lookup']['curve']) == 4


def test_two_process_hf_trainer(bracket_experiment, monkeypatch):
    from safetensors.torch import load_file
    root, corpus, config = bracket_experiment
    baseline, parallel = root / "hf-single-compare", root / "hf-parallel"
    monkeypatch.setenv("SM_MODEL_DIR", str(root / "hf-single-export"))
    torch.set_num_threads(1)
    cpt.train_function(*train_arguments(config, corpus, baseline))
    env={**os.environ,"OMP_NUM_THREADS":"1","TOKENIZERS_PARALLELISM":"false","SM_MODEL_DIR":str(root/'hf-ddp-export')}
    subprocess.run([sys.executable,str(Path(__file__).with_name('cpt_ddp_smoke.py')),str(config),str(corpus),str(parallel)],
                   env=env,check=True,timeout=150)
    a,b=[load_file(str(p / "checkpoint-3/model.safetensors")) for p in (baseline,parallel)]
    for key in a:
        torch.testing.assert_close(a[key],b[key],rtol=1e-4,atol=2e-6)


def test_notebook_and_recipes():
    import yaml
    root=Path(__file__).resolve().parents[1]
    notebook=json.loads((root/'training/run_cpt_job.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    for cell in notebook['cells']:
        if cell['cell_type']=='code': compile(''.join(cell['source']),'notebook','exec')
    assert 'entry_point="accelerate_sagemaker_train.sh"' in code
    assert '"script": "cpt.py"' in code
    for mode,budget in [('smoke',8388608),('full',0)]:
        arms = ('raw', 'sft') if mode == 'smoke' else ('raw', 'sft_low', 'sft_high')
        recipes=[yaml.safe_load((root/f'training/training_scripts/recipes/HuggingFaceTB--SmolLM2-135M-{arm}-{mode}.yaml').read_text()) for arm in arms]
        for recipe in recipes:
            parser = TrlParser((ModelConfig, cpt.ScriptArguments, TrainingArguments))
            local = {**recipe, "use_cpu": True, "bf16": False, "bf16_full_eval": False,
                     "tf32": False, "report_to": []}
            parsed_model, parsed_script, parsed_training = parser.parse_dict(local)
            assert parsed_script.paired_arm == recipe["paired_arm"]
            assert parsed_training.max_steps == recipe["max_steps"]
            assert recipe['initialize_from_scratch'] is True
            assert recipe['token_budget']==budget
            assert recipe['model_name_or_path']=='HuggingFaceTB/SmolLM2-135M'
            if mode == 'full':
                assert recipe['paired_sampling'] == 'single_pass'
                assert recipe['tokens_per_parameter'] * recipe['expected_parameters'] == 2690300160
                assert recipe['max_steps'] == -1
                assert recipe['warmup_ratio'] == 0.02
        assert all({k:v for k,v in recipes[0].items() if k!='paired_arm'} ==
                   {k:v for k,v in recipe.items() if k!='paired_arm'} for recipe in recipes[1:])


def test_conventional_jsonl_from_scratch(experiment, tmp_path, monkeypatch):
    root, corpus, config_path = experiment
    config=json.loads(config_path.read_text())
    data=tmp_path/'jsonl'
    data.mkdir()
    (data/'train.jsonl').write_text(''.join(json.dumps({'text':f'question {i} answer {i}'})+'\n' for i in range(8)))
    model=ModelConfig(model_name_or_path=config['model'],model_revision='main',dtype='float32',attn_implementation='sdpa')
    script=cpt.ScriptArguments(train_dataset_path=str(data),sp_size=1,dp_size=1,initialize_from_scratch=True,
                               max_seq_length=8,packing_strategy='wrapped',padding_free=False)
    args=TrainingArguments(output_dir=str(tmp_path/'normal-cpt'),use_cpu=True,per_device_train_batch_size=2,
        max_steps=1,learning_rate=0.001,report_to=[],save_steps=1,logging_steps=1,dataloader_pin_memory=False,
        disable_tqdm=True,seed=42)
    monkeypatch.setenv('SM_MODEL_DIR',str(tmp_path/'export'))
    cpt.train_function(model,script,args)
    assert list((tmp_path/'export').rglob('model.safetensors'))
