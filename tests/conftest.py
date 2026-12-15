"""Local fixtures for the direct builder and training compatibility tests."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from transformers import LlamaConfig, PreTrainedTokenizerFast, AutoTokenizer


def legacy_training_fixture(name, tmp_path_factory):
    root = tmp_path_factory.mktemp(name)
    with ZipFile(Path(__file__).parent / "fixtures/legacy_training_corpora.zip") as archive:
        for member in archive.namelist():
            if member.startswith(name + "/"):
                target = root / member.removeprefix(name + "/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
    config = root / "config.json"
    values = json.loads(config.read_text())
    values["model"] = str(root / "tiny-model")
    config.write_text(json.dumps(values))
    from instruction_pretraining.common import digest
    manifest_path = root / "corpus/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"] = values["model"]
    manifest.pop("fingerprint")
    manifest["fingerprint"] = digest(manifest)
    manifest_path.write_text(json.dumps(manifest))
    return root, root / "corpus", config


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    return legacy_training_fixture("experiment", tmp_path_factory)


@pytest.fixture(scope="module")
def raw_once_experiment(tmp_path_factory):
    return legacy_training_fixture("raw_once_experiment", tmp_path_factory)


@pytest.fixture(scope="module")
def bracket_experiment(tmp_path_factory):
    return legacy_training_fixture("bracket_experiment", tmp_path_factory)


@pytest.fixture
def tiny_chat_model(tmp_path):
    model = tmp_path / "model"
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = {v: i for i, v in enumerate(specials + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=specials[0],
                                       additional_special_tokens=specials[1:])
    tokenizer.save_pretrained(model)
    LlamaConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1).save_pretrained(model)
    return model


@pytest.fixture
def inputs(tiny_chat_model, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    model = tiny_chat_model
    tokenizer = AutoTokenizer.from_pretrained(model)
    overhead = len(tokenizer.encode("Question: \nAnswer: a", add_special_tokens=False)) + 1
    rows = [{"warc_record_id": str(i), "text": f"{i:02d}" + "r" * 97 if j == 0 else None,
             "instantiated_instruction": "x" * (target - overhead), "answer": "a", "template_id": j}
            for i in range(40) for j, target in enumerate((96, 104))]
    paths = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    for path, data in zip(paths, (rows[:40], rows[40:])):
        pq.write_table(pa.Table.from_pylist(data), path, row_group_size=3)
    return model, paths, rows


@pytest.fixture
def chat_corpus(inputs, tmp_path):
    from instruction_pretraining.stream_jsonl import build, parser
    model, paths, _ = inputs
    root = tmp_path / "chat-jsonl"
    args = parser().parse_args(["--output", str(root), "--model", str(model),
        "--model-revision", "local", "--dataset-revision", "local", "--raw-token-budget", "500",
        "--validation-fraction", "0.25", "--tokenizer-threads", "1", "--local-parquet", *map(str, paths)])
    build(args)
    return root
