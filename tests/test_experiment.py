import json

import numpy as np
import pytest
import torch
from transformers import LlamaConfig

from instruction_pretraining.common import checkpoint_steps
from instruction_pretraining.curriculum import acquisition
from instruction_pretraining.data import Corpus, SourceSchedule


def test_paired_corpus_and_schedule(experiment):
    _, path, _ = experiment
    corpus = Corpus(path)
    assert len(corpus.rows) == 20
    assert len({r["content_hash"] for r in corpus.rows}) == 20
    assert "missing" not in {r["source_id"] for r in corpus.rows}
    assert {r["split"] for r in corpus.rows} == {"train", "validation"}
    assert all(r["pair_count"] == 2 for r in corpus.rows)
    rows = [r for r in corpus.rows if r["split"] == "train"]
    schedule = SourceSchedule(rows, 17)
    for tokens in [0, 1, 8, 37, 165]:
        exposure = schedule.exposure(tokens, 8)
        assert exposure["allocated_tokens"] == tokens
    assert schedule.exposure(165, 8)["seen_sources"] == len(rows)
    assert [schedule.at(i)[0]["source_id"] for i in range(30)] == [SourceSchedule(rows, 17).at(i)[0]["source_id"] for i in range(30)]
    row = rows[0]
    for arm in ("raw", "sft", "answers"):
        inputs, labels, mask = corpus.block(row, arm, 0, 8, 5)
        assert (labels != -100).sum() == mask.sum() == 5
        np.testing.assert_array_equal(inputs[1:5], labels[:4])
        assert (labels[5:] == -100).all()
        a = corpus.block(row, arm, 0, 8)[1][-1]
        b = corpus.block(row, arm, 1, 8)[0][0]
        assert a == b
    with open(path / "raw.bin", "r+b") as handle:
        original = handle.read(1)
        handle.seek(0)
        handle.write(bytes([original[0] ^ 1]))
    try:
        with pytest.raises(ValueError, match="Corpus changed"):
            Corpus(path)
    finally:
        with open(path / "raw.bin", "r+b") as handle:
            handle.write(original)


def test_smollm_parameter_budget():
    from transformers import AutoModelForCausalLM
    # Architecture fields verified against the pinned HF config, without downloading weights.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(LlamaConfig(vocab_size=49152, hidden_size=576,
            intermediate_size=1536, num_hidden_layers=30, num_attention_heads=9, num_key_value_heads=3,
            tie_word_embeddings=True, attention_bias=False))
    assert sum(p.numel() for p in model.parameters()) == 134515008
    assert 20 * sum(p.numel() for p in model.parameters()) == 2690300160


def test_probe_generator():
    from instruction_pretraining.probes import generate
    first = generate(per_family=8)
    assert first == generate(per_family=8)
    assert len(first) == len({r["id"] for r in first}) == 56
    assert {r["family"] for r in first} == {"copy", "first", "last", "reverse", "sort", "addition", "parity"}


def test_elemental_adaptation_and_case_scoring():
    from instruction_pretraining.elemental import generate, apply
    from instruction_pretraining.evaluate import normalize
    rows = generate(per_family=8)
    assert len(rows) == 26 * 8
    assert len({row["family"] for row in rows}) == 26
    assert rows == generate(per_family=8)
    for row in rows:
        assert row["input"] not in row["demonstration_inputs"]
        assert len(row["demonstration_inputs"]) == 5
        answer = apply(row["input"], row["operations"])
        assert row["answers"] == [" ".join(answer) if row["spaced"] else answer]
    assert normalize("AbC", True) != normalize("ABC", True)
    assert normalize("  A  B C ", True) == "A B C"


def test_audit(experiment):
    from instruction_pretraining.audit import audit
    _, corpus, config = experiment
    report = audit(corpus, config)
    assert report["token_budget"] == 165
    assert report["all_training_sources_will_be_seen"]
    assert report["planned_exposure"]["allocated_tokens"] == 165


def test_raw_once_selection_and_training(raw_once_experiment):
    from paired_pretraining import PairedTrainDataset
    from instruction_pretraining.audit import audit
    _, path, config = raw_once_experiment
    corpus = Corpus(path)
    rows = [r for r in corpus.rows if r["split"] == "train"]
    assert sum(r["training_tokens"] for r in rows) == 165
    assert all(r["training_tokens"] == r["raw"]["length"] for r in rows[:-1])
    assert 0 < rows[-1]["training_tokens"] <= rows[-1]["raw"]["length"]
    source_sets = []
    for arm in ("raw", "sft"):
        dataset = PairedTrainDataset(corpus, arm, 8, 165, 64, 17, "raw_once")
        targets = np.concatenate([dataset[i]["labels"] for i in range(len(dataset))])
        assert (targets != -100).sum() == 165
        expected = []
        used = {}
        for row, offset, count in dataset.schedule.segments(0, 165):
            assert offset == 0
            used[row["source_id"]] = count
            info = row[arm]
            stream = corpus.streams[arm][info["offset"]:info["offset"] + info["length"]]
            expected.extend(np.resize(stream, count))
        np.testing.assert_array_equal(targets[:165], expected)
        assert (targets[165:] == -100).all()
        source_sets.append(used)
        for tokens in (0, 1, 7, 64, 128, 165):
            exposure = dataset.schedule.exposure(tokens, 8)
            assert exposure["allocated_tokens"] == tokens
            assert exposure["raw"]["repeated_tokens"] == 0
    assert source_sets[0] == source_sets[1] == {r["source_id"]: r["training_tokens"] for r in rows}
    report = audit(path, config)
    assert report["all_training_sources_will_be_seen"]
    assert report["planned_exposure"]["sft"]["repeated_tokens"] > 0
    assert report["planned_exposure"]["sft"]["unseen_tokens"] > 0
    with pytest.raises(ValueError, match="budget must match"):
        PairedTrainDataset(corpus, "raw", 8, 164, 64, 17, "raw_once")


def test_raw_once_rejects_smoke_pool(experiment):
    from paired_pretraining import PairedTrainDataset
    _, path, _ = experiment
    with pytest.raises(ValueError, match="prepared with a raw token budget"):
        PairedTrainDataset(Corpus(path), "raw", 8, 165, 64, 17, "raw_once")


def test_curriculum_acquisition():
    assert acquisition([(0, 0.1), (10, 0.8), (20, 0.9)], 0.8) == {
        "status": "interval_censored", "lower_tokens": 0, "upper_tokens": 10, "confirmed_at_tokens": 20}
    assert acquisition([(0, 0.9), (10, 0.9)], 0.8)["status"] == "left_censored"
    assert acquisition([(0, 0.1), (10, 0.9)], 0.8)["status"] == "right_censored"
    assert checkpoint_steps(100) == [0, 1, 2, *range(5, 101, 5)]
