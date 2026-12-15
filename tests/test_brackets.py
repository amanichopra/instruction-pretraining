import itertools
import math
import random

import numpy as np
import pytest

from instruction_pretraining.brackets import select_brackets
from instruction_pretraining.data import Corpus
from instruction_pretraining.audit import audit
from paired_pretraining import PairedTrainDataset


def test_complete_pair_subset_selection_against_exhaustive_search():
    rng = random.Random(42)
    for _ in range(100):
        lengths = [rng.randint(1, 30) for _ in range(rng.randint(1, 9))]
        raw = rng.randint(10, 100)
        tolerance = 0.2
        sums = {sum(n for n, used in zip(lengths, mask) if used)
                for mask in itertools.product((False, True), repeat=len(lengths))}
        below = [n for n in sums if math.ceil(raw * (1 - tolerance)) <= n < raw]
        above = [n for n in sums if raw < n <= math.floor(raw * (1 + tolerance))]
        chosen = select_brackets(lengths, raw, tolerance)
        if not below or not above:
            assert chosen is None
        else:
            assert chosen == select_brackets(lengths, raw, tolerance)
            for arm, expected in (("sft_low", max(below)), ("sft_high", min(above))):
                assert len(chosen[arm]) == len(set(chosen[arm]))
                assert sum(lengths[i] for i in chosen[arm]) == expected


def test_brackets_cannot_be_fabricated_by_repeating_or_truncating():
    assert select_brackets([90], 100) is None
    assert select_brackets([100], 100) is None  # Equality alone cannot bracket.
    assert select_brackets([120, 130], 100) is None
    assert select_brackets([95, 105], 100) == {"sft_low": [0], "sft_high": [1]}
    assert select_brackets([30, 40, 60], 100, 0.2) is None
    with pytest.raises(ValueError):
        select_brackets([0, 100], 100)


def test_bracket_corpus_and_one_complete_pass(bracket_experiment):
    _, path, config = bracket_experiment
    corpus = Corpus(path)
    assert corpus.arms == ("raw", "sft_low", "sft_high")
    selection = corpus.manifest["selection"]
    assert selection["token_budget"] == 140
    assert selection["raw_budget_overshoot"] == 24
    assert selection["train_tokens"] == {"raw": 164, "sft_low": 156, "sft_high": 172}
    rows = [r for r in corpus.rows if r["split"] == "train"]
    assert len(rows) == 4
    for row in corpus.rows:
        raw, low, high = [row[a]["length"] for a in corpus.arms]
        assert 0.9 * raw <= low < raw < high <= 1.1 * raw
        for arm in ("sft_low", "sft_high"):
            pairs = row["selected_pairs"][arm]
            assert pairs
            assert len({p["pair_hash"] for p in pairs}) == len(pairs)
            assert sum(p["length"] for p in pairs) == row[arm]["length"]
            # Every selected pair terminates at EOS, including the last one.
            offset = row[arm]["offset"]
            for pair in pairs:
                offset += pair["length"]
                assert corpus.streams[arm][offset - 1] == 0
    orders = []
    for arm in corpus.arms:
        budget = selection["train_tokens"][arm]
        dataset = PairedTrainDataset(corpus, arm, 8, budget, 64, 17, "single_pass")
        batches = [dataset[i] for i in range(len(dataset))]
        labels = np.concatenate([b["labels"] for b in batches])
        inputs = np.concatenate([b["input_ids"] for b in batches])
        expected, expected_inputs, order = [], [], []
        for i in dataset.schedule.order:
            row = rows[i]
            info = row[arm]
            stream = corpus.streams[arm][info["offset"]:info["offset"] + info["length"]]
            expected.extend(stream)
            expected_inputs.extend([0, *stream[:-1]])
            order.append(row["source_id"])
        np.testing.assert_array_equal(labels[:budget], expected)
        np.testing.assert_array_equal(inputs[:budget], expected_inputs)
        assert (labels[budget:] == -100).all()
        assert sum(b["attention_mask"].sum() for b in batches if (b["labels"] != -100).any()) == budget
        orders.append(order)
        exposure = dataset.schedule.exposure(budget, 8)
        assert exposure["repeated_tokens"] == exposure["unseen_tokens"] == 0
        assert exposure["completed_sources"] == len(rows)
        with pytest.raises(ValueError, match="all"):
            PairedTrainDataset(corpus, arm, 8, budget - 1, 64, 17, "single_pass")
    assert orders[0] == orders[1] == orders[2]
    with pytest.raises(ValueError, match="require single_pass"):
        PairedTrainDataset(corpus, "raw", 8, 164, 64, 17)
    report = audit(path, config)
    assert report["single_pass_arms"]["sft_low"]["ratio_to_raw"] < 1
    assert report["single_pass_arms"]["sft_high"]["ratio_to_raw"] > 1


def test_audit_rejects_wrong_selection_target(bracket_experiment, tmp_path):
    import json
    _, corpus, config = bracket_experiment
    recipe = {**json.loads(config.read_text()), "tokens_per_parameter": 20, "expected_parameters": 134515008}
    path = tmp_path / "full.json"
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="selection target"):
        audit(corpus, path)
