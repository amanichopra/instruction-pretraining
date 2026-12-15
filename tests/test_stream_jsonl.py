import io
import json
from pathlib import Path
import shutil
from collections import Counter
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from transformers import AutoTokenizer

from instruction_pretraining import stream_jsonl as stream
from instruction_pretraining.chat_format import render_chat
from instruction_pretraining.common import digest, split_for
from instruction_pretraining.sagemaker_corpus import validate_jsonl_manifest


def args_for(inputs, output, *extra):
    model, paths, _ = inputs
    return stream.parser().parse_args(["--output", str(output), "--model", str(model),
        "--model-revision", "local", "--dataset-revision", "local", "--raw-token-budget", "500",
        "--validation-fraction", "0.25", "--tokenizer-threads", "1", "--batch-docs", "3",
        "--local-parquet", *map(str, paths), *extra])


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    # The builder deliberately directs caches to its own output directory.
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE", "TMPDIR",
                "TOKENIZERS_PARALLELISM", "RAYON_NUM_THREADS", "HF_XET_CHUNK_CACHE_SIZE_BYTES"):
        monkeypatch.setenv(key, "unused")


def read_records(root, arm, split):
    return [json.loads(line) for p in sorted((root / arm / split).glob("*.jsonl"))
            for line in p.read_text().splitlines()]


@pytest.mark.parametrize("workers", [1, 3])
def test_direct_output_matches_original_pair_rule_and_stops(inputs, tmp_path, monkeypatch, workers):
    import sqlite3
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("Direct builder must never use SQLite"))
    root = tmp_path / "out"
    args = args_for(inputs, root, "--workers", str(workers))
    manifest = stream.build(args)
    assert len(manifest["shards"]) == 1  # Do not download/read the second shard once the target is met.
    assert manifest["arms"] == ["raw", "sft_low"]
    assert not list(root.rglob("*.sqlite")) and not (root / "sft_high").exists()
    assert not (root / "_working").exists()
    assert validate_jsonl_manifest(manifest, 500, str(inputs[0]), "local") == manifest["tokens"]["train"]
    tokenizer = AutoTokenizer.from_pretrained(root / "assets/tokenizer")
    for split in ("train", "validation"):
        raw, sft = [read_records(root, a, split) for a in stream.ARMS]
        assert [r["source_id"] for r in raw] == [r["source_id"] for r in sft]
        for r, s in zip(raw, sft):
            original = [x for x in inputs[2] if x["warc_record_id"] == r["source_id"]]
            pairs = sorted([(x["instantiated_instruction"], x["answer"], str(x["template_id"])) for x in original],
                           key=lambda p: digest([r["source_id"], p[0], p[1]]))
            assert tokenizer.encode(r["text"], add_special_tokens=False) == (
                tokenizer.encode(original[0]["text"], add_special_tokens=False) + [tokenizer.eos_token_id])
            # Fixture pairs are 96 and 104 plain-format tokens against 100 raw.
            keys = [digest([q, a]) for q, a, template in pairs if template == "0"]
            assert s["text"] == "".join(render_chat(q, a) for q, a, _ in pairs if digest([q, a]) in keys)
            assert len(tokenizer.encode(s["text"], add_special_tokens=False)) == s["token_count"]
    original = stream.process_shard
    monkeypatch.setattr(stream, "process_shard", lambda *a, **k: pytest.fail("Completed input was reprocessed"))
    assert stream.build(args) == manifest
    monkeypatch.setattr(stream, "process_shard", original)
    args.raw_token_budget += 1
    with pytest.raises(ValueError, match="settings changed"):
        stream.build(args)


@pytest.mark.parametrize("workers", [1, 3])
def test_hub_download_and_resume(inputs, tmp_path, monkeypatch, workers):
    import huggingface_hub
    filename = "data/train-00000-of-00001.parquet"
    calls = []
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files",
                        lambda *a, **k: [filename])

    def download(repo_id, name, *, repo_type, revision, local_dir):
        assert (repo_id, name, repo_type, revision) == (stream.DATASET, filename, "dataset", "local")
        calls.append(name)
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs[1][0], path)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    args = args_for(inputs, tmp_path / "hub", "--workers", str(workers))
    args.local_parquet = None
    manifest = stream.build(args)
    assert manifest["shards"][0]["path"] == filename
    assert manifest["tokens"]["train"]["raw"] >= 500
    assert stream.build(args) == manifest
    assert calls == [filename]


def test_extend_pool_and_resume_equals_clean_build(inputs, tmp_path):
    first_train = sum(split_for("text:" + digest(" ".join(r["text"].split()).casefold()), 42, .25) == "train"
                      for r in inputs[2][:40] if r["text"] is not None)
    target = (first_train + 1) * 100
    resumed = tmp_path / "resumed"
    args = args_for(inputs, resumed, "--max-shards", "1", "--raw-token-budget", str(target))
    with pytest.raises(ValueError, match="Increase --max-shards"):
        stream.build(args)
    receipt = resumed / "_state/part-00000.json"
    timestamp = receipt.stat().st_mtime_ns
    args.max_shards = 2
    args.workers = 3  # An existing sequential run can resume with more processes.
    args.batch_docs = 7
    actual = stream.build(args)
    assert receipt.stat().st_mtime_ns == timestamp
    args.output = str(tmp_path / "clean")
    args.workers = 1
    args.batch_docs = 3
    expected = stream.build(args)
    assert actual == expected


@pytest.mark.parametrize("problem", ["conflicting"])
def test_invalid_grouping_is_rejected(inputs, tmp_path, problem):
    rows = list(inputs[2][:4])
    if problem == "missing":
        rows[0] = {**rows[0], "text": None}
    else:
        rows[1] = {**rows[1], "text": "conflicting"}
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="source ID|no raw text|Conflicting"):
        list(stream.documents(path, set(), io.BytesIO(), Counter()))


def test_cross_shard_id_and_content_checks(inputs, tmp_path):
    model, paths, rows = inputs
    pq.write_table(pa.Table.from_pylist(rows[:40]), paths[1])
    args = args_for(inputs, tmp_path / "bad", "--raw-token-budget", "100000", "--workers", "3")
    with pytest.raises(ValueError, match="Increase --max-shards"):
        stream.build(args)
    assert not (Path(args.output) / "manifest.json").exists()
    receipt = stream.read_signed(Path(args.output) / "_state/part-00001.json")
    assert receipt["counts"]["cross_shard_source_occurrences"] == 20
    assert receipt["files"] == {}
    assert (Path(args.output) / "_state/ids-00001.bin").stat().st_size == 0
    # Distinct IDs with identical content are deduplicated, with the same split.
    duplicate = [{**r, "warc_record_id": "copy-" + r["warc_record_id"]} for r in rows[:40]]
    pq.write_table(pa.Table.from_pylist(duplicate), paths[1])
    args = args_for(inputs, tmp_path / "dedup", "--raw-token-budget", "100000")
    with pytest.raises(ValueError, match="Increase --max-shards"):
        stream.build(args)
    second = stream.read_signed(Path(args.output) / "_state/part-00001.json")
    assert second["files"] == {}


@pytest.mark.parametrize("workers", [1, 3])
def test_identical_noncontiguous_groups_preserve_output_and_resume(inputs, tmp_path, workers):
    args = args_for(inputs, tmp_path / "clean", "--workers", str(workers))
    clean = stream.build(args)
    model, paths, rows = inputs
    # Two separated repeats, including reordered pairs and a repeat at EOF.
    pq.write_table(pa.Table.from_pylist(rows[:40] + rows[:2] + list(reversed(rows[2:4]))), paths[0], row_group_size=3)
    args.output = str(tmp_path / "duplicates")
    actual = stream.build(args)
    assert actual["counts"]["noncontiguous_sources_merged"] == 2
    assert actual["counts"]["documents"] == clean["counts"]["documents"]
    assert actual["files"] == clean["files"]
    assert actual["tokens"] == clean["tokens"]
    assert actual["source_order_sha256"] == clean["source_order_sha256"]
    assert stream.build(args) == actual


def test_conflicting_repeated_raw_is_not_discarded(inputs, tmp_path):
    rows = inputs[2][:4]
    repeated = [dict(r) for r in rows[:2]]
    repeated[0]["text"] += " changed"
    pq.write_table(pa.Table.from_pylist(rows + repeated), inputs[1][0])
    args = args_for(inputs, tmp_path / "changed")
    with pytest.raises(ValueError, match="Conflicting raw text"):
        stream.build(args)
    assert not (Path(args.output) / "manifest.json").exists()
    assert not list((Path(args.output) / "_state").glob("part-*.json"))


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("raw_last", [False, True])
def test_split_pairs_selected_together_at_first_occurrence(inputs, tmp_path, workers, raw_last):
    args = args_for(inputs, tmp_path / "contiguous", "--workers", str(workers))
    expected = stream.build(args)
    _, paths, rows = inputs
    pair = rows[:2] if not raw_last else list(reversed(rows[:2]))
    # Neither isolated group can qualify for both brackets. Their union can.
    scattered = [pair[0], *rows[2:10], pair[1], *rows[10:40]]
    pq.write_table(pa.Table.from_pylist(scattered), paths[0], row_group_size=3)
    args.output = str(tmp_path / "split")
    actual = stream.build(args)
    assert actual["counts"]["noncontiguous_sources_merged"] == 1
    assert actual["files"] == expected["files"]
    assert actual["tokens"] == expected["tokens"]
    assert actual["source_order_sha256"] == expected["source_order_sha256"]
    assert stream.build(args) == actual


def test_group_union_preserves_all_distinct_pairs_and_first_template(inputs, tmp_path):
    rows = [dict(r) for r in inputs[2][:4]]
    repeated = [{**rows[0], "template_id": 999},
                {**rows[1], "answer": "new answer"},
                {**rows[1], "instantiated_instruction": "new question"}]
    path = tmp_path / "union.parquet"
    pq.write_table(pa.Table.from_pylist(rows + repeated), path, row_group_size=2)
    counts, ids = Counter(), io.BytesIO()
    result = list(stream.documents(path, set(), ids, counts))
    assert [r[0] for r in result] == [rows[0]["warc_record_id"], rows[2]["warc_record_id"]]
    expected = {}
    for row in rows[:2] + repeated:
        expected.setdefault((row["instantiated_instruction"], row["answer"]), str(row["template_id"]))
    assert {(q, a): t for q, a, t in result[0][2]} == expected
    assert len(expected) == 4
    assert len(ids.getvalue()) == 64
    assert counts["input_rows"] == len(rows + repeated)


def test_corrupt_resume_output_rejected(inputs, tmp_path):
    args = args_for(inputs, tmp_path / "out")
    manifest = stream.build(args)
    name = next(n for n in manifest["files"] if n.endswith(".jsonl"))
    with (Path(args.output) / name).open("a") as handle:
        handle.write("corrupt")
    with pytest.raises(ValueError, match="Completed file changed"):
        stream.build(args)


@pytest.mark.parametrize("reason", ["no_brackets", "missing_raw"])
@pytest.mark.parametrize("workers", [1, 3])
def test_first_qualifying_occurrence_can_be_in_later_shard(inputs, tmp_path, reason, workers):
    _, paths, rows = inputs
    training = [r for r in rows[:40] if r["text"] is not None and
                split_for("text:" + digest(" ".join(r["text"].split()).casefold()), 42, .25) == "train"]
    sid = training[0]["warc_record_id"]
    pair = [r for r in rows[:40] if r["warc_record_id"] == sid]
    first = []
    for row in rows[:40]:
        if row["warc_record_id"] == sid:
            if reason == "no_brackets" and row["text"] is None:
                continue
            if reason == "missing_raw":
                row = {**row, "text": None}
        first.append(row)
    pq.write_table(pa.Table.from_pylist(first), paths[0])
    pq.write_table(pa.Table.from_pylist(pair), paths[1])
    args = args_for(inputs, tmp_path / reason, "--raw-token-budget", str(len(training) * 100),
                    "--workers", str(workers))
    manifest = stream.build(args)
    assert manifest["counts"]["cross_shard_source_occurrences"] == 1
    for arm in stream.ARMS:
        records = read_records(Path(args.output), arm, "train")
        assert [r["source_id"] for r in records].count(sid) == 1
        assert records[-1]["source_id"] == sid
    assert stream.build(args) == manifest


def test_resume_old_receipts_keeps_selected_pairs_and_skips_later_occurrences(inputs, tmp_path):
    _, paths, rows = inputs
    extra = [{**r, "answer": "later answer"} for r in rows[:2]]
    pq.write_table(pa.Table.from_pylist(extra + rows[40:]), paths[1])
    training = sum(r["text"] is not None and
                   split_for("text:" + digest(" ".join(r["text"].split()).casefold()), 42, .25) == "train"
                   for r in rows[:40])
    root = tmp_path / "old-run"
    args = args_for(inputs, root, "--raw-token-budget", str((training + 1) * 100), "--max-shards", "1")
    with pytest.raises(ValueError, match="Increase --max-shards"):
        stream.build(args)
    receipt_path = root / "_state/part-00000.json"
    receipt = stream.read_signed(receipt_path)
    receipt.pop("source_policy")
    receipt.pop("fingerprint")
    stream.atomic_json(receipt_path, stream.signed(receipt))
    before = receipt_path.read_bytes()
    files = {name: (root / name).read_bytes() for name in receipt["files"]}
    args.max_shards = 2
    args.workers = 3
    manifest = stream.build(args)
    assert receipt_path.read_bytes() == before
    assert all((root / name).read_bytes() == value for name, value in files.items())
    assert manifest["selection"]["source_policy_applied_from_shard"] == 2
    assert manifest["counts"]["cross_shard_source_occurrences"] == 1
    assert manifest["counts"]["already_selected_content_skipped"] >= 1
    assert stream.build(args) == manifest


class MissingKey(Exception):
    pass


class FakeS3:
    exceptions = SimpleNamespace(NoSuchKey=MissingKey)

    def __init__(self):
        self.objects, self.calls, self.fail_upload = {}, [], False

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise MissingKey(Key)
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys):
        return {"KeyCount": sum(k.startswith(Prefix) for k in self.objects)}

    def put_object(self, Bucket, Key, Body, **kwargs):
        if kwargs.get("IfNoneMatch") and Key in self.objects:
            raise ValueError("Existing owner")
        self.calls.append(Key)
        self.objects[Key] = (Body, {})

    def upload_file(self, Filename, Bucket, Key, ExtraArgs):
        if self.fail_upload and Key.endswith(".jsonl"):
            raise RuntimeError("upload interrupted")
        self.calls.append(Key)
        self.objects[Key] = (Path(Filename).read_bytes(), ExtraArgs["Metadata"])

    def head_object(self, Bucket, Key):
        body, metadata = self.objects[Key]
        return {"ContentLength": len(body), "Metadata": metadata}


@pytest.mark.parametrize("workers", [1, 3])
def test_s3_upload_failure_resume_and_eviction(inputs, tmp_path, workers):
    root = tmp_path / "remote"
    args = args_for(inputs, root, "--s3-output", "s3://test/new-prefix", "--workers", str(workers))
    remote = FakeS3()
    remote.fail_upload = True
    with pytest.raises(RuntimeError, match="upload interrupted"):
        stream.build(args, remote)
    assert not (root / "_state/part-00000.json").exists()
    assert list((root / "raw").rglob("*.jsonl"))  # Not deleted before successful upload.
    assert "new-prefix/manifest.json" not in remote.objects
    remote.fail_upload = False
    args.workers = 4 - workers  # Switch parallelism while recovering a failed upload.
    actual = stream.build(args, remote)
    assert not list((root / "raw").rglob("*.jsonl"))
    assert not list((root / "sft_low").rglob("*.jsonl"))
    assert remote.calls[-1] == "new-prefix/manifest.json"
    assert stream.build(args, remote) == actual
    for name, size in actual["file_sizes"].items():
        assert len(remote.objects["new-prefix/" + name][0]) == size
    args.output = str(tmp_path / "different-owner")
    with pytest.raises(ValueError, match="another build"):
        stream.build(args, remote)
