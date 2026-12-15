import copy
import json
from pathlib import Path

import pytest

from instruction_pretraining.chat_format import CHAT_TEMPLATE
from instruction_pretraining.common import BRACKET_ARMS, MODEL, MODEL_REVISION, digest, file_hash, write_json
from instruction_pretraining.sagemaker_corpus import upload_corpus, validate_full_manifest


def signed(manifest):
    result = copy.deepcopy(manifest)
    result.pop("fingerprint", None)
    result["fingerprint"] = digest(result)
    return result


@pytest.fixture
def chat_manifest():
    return signed({"arms": list(BRACKET_ARMS), "model": MODEL, "model_revision": MODEL_REVISION,
        "selection": {"method": "chat_reformatted_pairs", "token_budget": 1000, "whole_documents": True,
                      "raw_budget_overshoot": 1, "train_tokens": {"raw": 1001, "sft_low": 1020, "sft_high": 1080}},
        "formatting": {"sft": "chatml", "chat_template": CHAT_TEMPLATE},
        "conversion": {"source_and_pair_identity_preserved": True, "input_checksums_verified": True}})


def test_chat_launch_accepts_overhead_but_preserves_budget_checks(chat_manifest):
    assert validate_full_manifest(chat_manifest, 1000)["sft_low"] > 1001
    with pytest.raises(ValueError, match="target"):
        validate_full_manifest(chat_manifest, 2000)
    changed = copy.deepcopy(chat_manifest)
    changed["selection"]["train_tokens"]["raw"] = 1002
    with pytest.raises(ValueError, match="fingerprint"):
        validate_full_manifest(changed, 1000)
    with pytest.raises(ValueError, match="overshoot"):
        validate_full_manifest(signed(changed), 1000)
    changed = copy.deepcopy(chat_manifest)
    changed["selection"]["method"] = "sft_brackets"
    with pytest.raises(ValueError, match="totals"):
        validate_full_manifest(signed(changed), 1000)
    changed["selection"]["train_tokens"]["sft_low"] = 980
    assert validate_full_manifest(signed(changed), 1000)["sft_low"] == 980


class FakeS3:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def upload_file(self, filename, bucket, key, ExtraArgs, Callback):
        if self.fail:
            raise RuntimeError("simulated upload failure")
        data = Path(filename).read_bytes()
        self.calls.append((key, data))
        assert ExtraArgs["Metadata"]["sha256"] == file_hash(filename)
        Callback(len(data))

    def put_object(self, Bucket, Key, Body, ContentType):
        self.calls.append((Key, Body))


def test_upload_only_manifest_files_and_publish_last(tmp_path, chat_manifest):
    for name in ("raw.bin", "sft_low.bin", "sft_high.bin", "sources.jsonl", "staging.sqlite", "conversion-state.json"):
        (tmp_path / name).write_bytes(name.encode())
    chat_manifest["files"] = {n: file_hash(tmp_path / n) for n in
                              ("raw.bin", "sft_low.bin", "sft_high.bin", "sources.jsonl")}
    write_json(tmp_path / "manifest.json", signed(chat_manifest))
    s3 = FakeS3()
    assert upload_corpus(tmp_path, "bucket", "corpora/test", s3) == "s3://bucket/corpora/test"
    assert s3.calls[-1][0] == "corpora/test/manifest.json"
    assert {key for key, _ in s3.calls[:-1]} == {f"corpora/test/{n}" for n in chat_manifest["files"]}
    assert json.loads(s3.calls[-1][1])["fingerprint"] == signed(chat_manifest)["fingerprint"]
    failing = FakeS3(fail=True)
    with pytest.raises(RuntimeError, match="upload failure"):
        upload_corpus(tmp_path, "bucket", "failed", failing)
    assert not failing.calls  # Never publish the completion manifest after failure.
    (tmp_path / "sft_high.bin").write_bytes(b"changed")
    untouched = FakeS3()
    with pytest.raises(ValueError, match="Corpus changed"):
        upload_corpus(tmp_path, "bucket", "bad", untouched)
    assert untouched.calls == []
