"""Publish manifest-listed corpus files and validate the full training selection."""
import json
from pathlib import Path
import threading
import time

from .chat_format import CHAT_TEMPLATE
from .common import BRACKET_ARMS, MODEL, MODEL_REVISION, digest, file_hash


def validate_full_manifest(manifest, raw_target, model=MODEL, model_revision=MODEL_REVISION):
    body = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if digest(body) != manifest["fingerprint"]:
        raise ValueError("Corpus manifest fingerprint mismatch")
    selection = manifest.get("selection", {})
    method = selection.get("method")
    if method not in ("sft_brackets", "chat_reformatted_pairs"):
        raise ValueError("Full runs require a bracketed or converted ChatML corpus")
    if selection.get("token_budget") != raw_target or not selection.get("whole_documents"):
        raise ValueError("Raw selection target/whole-document policy differs")
    if tuple(manifest["arms"]) != BRACKET_ARMS:
        raise ValueError("Full corpus must have raw, sft_low and sft_high")
    if manifest["model"] != model or manifest["model_revision"] != model_revision:
        raise ValueError("Model/tokenizer revision differs from corpus")
    totals = selection["train_tokens"]
    if any(not isinstance(totals.get(a), int) or totals[a] <= 0 for a in BRACKET_ARMS):
        raise ValueError("Invalid training token totals")
    if totals["raw"] < raw_target or totals["raw"] - raw_target != selection.get("raw_budget_overshoot"):
        raise ValueError("Raw total/overshoot differs from the selection target")
    if method == "sft_brackets":
        if not totals["sft_low"] < totals["raw"] < totals["sft_high"]:
            raise ValueError("Plain bracketed token totals are inconsistent")
    else:
        formatting, conversion = manifest.get("formatting", {}), manifest.get("conversion", {})
        if formatting.get("sft") != "chatml" or formatting.get("chat_template") != CHAT_TEMPLATE:
            raise ValueError("Unexpected chat formatting")
        if not conversion.get("source_and_pair_identity_preserved") or not conversion.get("input_checksums_verified"):
            raise ValueError("Chat conversion preservation/checksum checks are missing")
        # Low/high name the parent selections; ChatML overhead can cross old bounds.
    return totals


def validate_jsonl_manifest(manifest, raw_target, model=MODEL, model_revision=MODEL_REVISION):
    body = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if digest(body) != manifest["fingerprint"]:
        raise ValueError("JSONL manifest fingerprint mismatch")
    if manifest.get("schema") != "pretraining_jsonl_v1" or not manifest.get("token_roundtrip_verified"):
        raise ValueError("Use a completed token-verified JSONL export")
    arms = tuple(manifest["arms"])
    if arms not in (BRACKET_ARMS, ("raw", "sft_low")) or manifest["model"] != model or manifest["model_revision"] != model_revision:
        raise ValueError("JSONL arms or model identity differs")
    if any(manifest["source_counts"].get(s, 0) <= 0 for s in ("train", "validation")):
        raise ValueError("Both train and validation sources are required")
    totals = manifest["tokens"]["train"]
    selection = manifest["selection"]
    if (selection.get("token_budget") != raw_target or selection.get("train_tokens") != totals or
            totals["raw"] < raw_target or totals["raw"] - raw_target != selection.get("raw_budget_overshoot")):
        raise ValueError("JSONL token totals differ from the selected corpus")
    if set(totals) != set(arms) or any(not isinstance(totals.get(a), int) or totals[a] <= 0 for a in arms):
        raise ValueError("Invalid JSONL training totals")
    policy = manifest.get("training_policy", {})
    if policy.get("add_bos_token") is not False or policy.get("add_eos_token") is not False:
        raise ValueError("JSONL export must retain original token boundaries")
    return totals


def upload_corpus(corpus_path, bucket, prefix, s3_client):
    """Verify local files, upload only the manifest's list, publish manifest last."""
    root = Path(corpus_path).resolve()
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    body = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if digest(body) != manifest["fingerprint"]:
        raise ValueError("Corpus manifest fingerprint mismatch")
    prefix = prefix.strip("/")
    if not bucket or not prefix:
        raise ValueError("Specify an S3 bucket and a corpus prefix")
    paths = {}
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name == "manifest.json":
            raise ValueError(f"Invalid corpus file name: {name}")
        print(json.dumps({"phase": "verifying_upload_file", "file": name}), flush=True)
        if file_hash(path) != expected:
            raise ValueError(f"Corpus changed: {name}")
        paths[name] = path
    for name, path in paths.items():
        s3_client.upload_file(str(path), bucket, f"{prefix}/{name}",
                              ExtraArgs={"Metadata": {"sha256": manifest["files"][name]}},
                              Callback=UploadProgress(name, path.stat().st_size))
        print(json.dumps({"phase": "uploaded", "file": name, "bytes": path.stat().st_size}), flush=True)
    s3_client.put_object(Bucket=bucket, Key=f"{prefix}/manifest.json",
                         Body=manifest_bytes, ContentType="application/json")
    uri = f"s3://{bucket}/{prefix}"
    print(json.dumps({"phase": "corpus_uploaded", "uri": uri, "fingerprint": manifest["fingerprint"]}), flush=True)
    return uri


class UploadProgress:
    def __init__(self, name, total):
        self.name, self.total, self.sent = name, total, 0
        self.last, self.lock = time.monotonic(), threading.Lock()

    def __call__(self, count):
        with self.lock:
            self.sent += count
            if time.monotonic() - self.last >= 15:
                print(json.dumps({"phase": "uploading", "file": self.name,
                                  "bytes": self.sent, "total_bytes": self.total}), flush=True)
                self.last = time.monotonic()
