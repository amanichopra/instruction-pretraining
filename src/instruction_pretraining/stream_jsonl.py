"""Build raw/SFT-low JSONLs directly from one Parquet shard at a time, without SQLite."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import signal
import time
import uuid

from .brackets import select_brackets
from .chat_format import CHAT_TEMPLATE, configure_chat_tokenizer, render_chat
from .common import DATASET, DATASET_REVISION, MODEL, MODEL_REVISION, digest, file_hash, split_for
from .corpus_io import atomic_json, log
from .stream_storage import OutputStore

ARMS = ("raw", "sft_low")
SOURCE_POLICY = "first_qualifying_normalized_raw_content_v1"


def fingerprint(source):
    return hashlib.sha256(source.encode()).digest()


def _add_source_row(sid, group, text, prompt, answer, template):
    if isinstance(text, str):
        if group[0] is not None and group[0] != text:
            raise ValueError(f"Conflicting raw text for {sid}")
        group[0] = text
    if all(isinstance(v, str) and v.strip() for v in (prompt, answer)):
        group[1].setdefault(digest([sid, prompt, answer]), (prompt, answer, str(template)))


def _merge_split_groups(parquet, columns, counts):
    """Read IDs first, then collect only sources occurring in separate groups.

    Keep first-occurrence order and all distinct pairs without retaining the
    full shard's text in memory. Ordinary contiguous sources use the main pass.
    """
    from bisect import bisect_right
    import pyarrow.compute as pc

    first, repeated = {}, {}
    previous, start, position = None, 0, 0

    def remember(sid, begin, end):
        if sid in first:
            repeated.setdefault(sid, [first[sid]]).append((begin, end))
        else:
            first[sid] = (begin, end)

    for batch in parquet.iter_batches(batch_size=65536, columns=["warc_record_id"]):
        for sid in batch.column(0).to_pylist():
            if not isinstance(sid, str) or not sid:
                raise ValueError("Missing source ID")
            if sid != previous:
                if previous is not None:
                    remember(previous, start, position)
                previous, start = sid, position
            position += 1
    if previous is not None:
        remember(previous, start, position)
    if not repeated:
        return {}
    del first
    offsets = [0]
    for i in range(parquet.num_row_groups):
        offsets.append(offsets[-1] + parquet.metadata.row_group(i).num_rows)
    row_groups = set()
    for ranges in repeated.values():
        for begin, end in ranges:
            row_groups.update(range(bisect_right(offsets, begin) - 1, bisect_right(offsets, end - 1)))
    merged = {sid: [None, {}] for sid in repeated}
    import pyarrow as pa
    keys = pa.array(list(merged))
    for batch in parquet.iter_batches(batch_size=8192, row_groups=sorted(row_groups), columns=columns):
        batch = batch.filter(pc.is_in(batch.column(0), value_set=keys))
        for row in batch.to_pylist():
            sid = row["warc_record_id"]
            _add_source_row(sid, merged[sid], row["text"], row["instantiated_instruction"],
                            row["answer"], row.get("template_id", ""))
    counts["noncontiguous_sources_merged"] += len(merged)
    counts["noncontiguous_groups_merged"] += sum(len(groups) - 1 for groups in repeated.values())
    log(phase="merged_noncontiguous_sources", sources=len(merged),
        extra_groups=counts["noncontiguous_groups_merged"])
    return merged


def documents(path, seen_ids, ids_file, counts):
    """Combine split groups within each shard before selecting any source pairs.

    Cross-shard repeats are candidates, not errors. The selection pass keeps
    the first qualifying normalized raw content; IDs are provenance only.
    """
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    columns = ["warc_record_id", "text", "instantiated_instruction", "answer"]
    if "template_id" in parquet.schema.names:
        columns.append("template_id")
    merged = _merge_split_groups(parquet, columns, counts)
    local_ids = set()
    source, group, skip = None, None, False

    def finish():
        if skip:
            return None
        raw, pairs = group
        counts["documents"] += 1
        if raw is None:
            counts["sources_without_raw_skipped"] += 1
            return None
        return source, raw, [pairs[key] for key in sorted(pairs)]

    for batch in parquet.iter_batches(batch_size=8192, columns=columns):
        data = batch.to_pydict()
        for sid, text, prompt, answer, template in zip(*(data[c] for c in columns[:4]),
                                                       data.get("template_id", [""] * batch.num_rows)):
            counts["input_rows"] += 1
            if sid != source:
                if source is not None:
                    document = finish()
                    if document is not None:
                        yield document
                skip = sid in local_ids
                if not skip:
                    key = fingerprint(sid)
                    if key in seen_ids:
                        counts["cross_shard_source_occurrences"] += 1
                    else:
                        seen_ids.add(key)
                        ids_file.write(key)
                    local_ids.add(sid)
                source, group = sid, merged[sid] if sid in merged else [None, {}]
            if sid not in merged:
                _add_source_row(sid, group, text, prompt, answer, template)
            if not all(isinstance(v, str) and v.strip() for v in (prompt, answer)):
                counts["invalid_pairs"] += 1
    if source is not None:
        document = finish()
        if document is not None:
            yield document

def render_batch(batch, tokenizer, eos_id, eos, tolerance):
    """Keep the original plain-text bracket rule; encode only the selected low chat."""
    texts, spans = [], []
    for sid, raw, pairs, content, split in batch:
        spans.append((len(texts), sid, raw, pairs, content, split))
        texts.append(raw)
        texts.extend(f"Question: {q}\nAnswer: {a}" for q, a, _ in pairs)
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    selected, outputs = [], []
    for start, sid, raw, pairs, content, split in spans:
        raw_ids = encoded[start].ids + [eos_id]
        chosen = select_brackets([len(encoded[start + i + 1].ids) + 1 for i in range(len(pairs))],
                                 len(raw_ids), tolerance)
        if chosen is None:
            continue
        low = [pairs[i] for i in chosen["sft_low"]]
        selected.append((sid, content, split, raw_ids, low))
        outputs.extend([raw + eos, "".join(render_chat(q, a) for q, a, _ in low)])
    final_ids = tokenizer.encode_batch(outputs, add_special_tokens=False) if outputs else []
    for i, (sid, content, split, raw_ids, low) in enumerate(selected):
        if final_ids[2 * i].ids != raw_ids:
            raise ValueError(f"Appending EOS changed raw token IDs for {sid}")
        records = {arm: {"source_id": sid, "text": outputs[2 * i + j],
                         "token_count": len(final_ids[2 * i + j].ids)} for j, arm in enumerate(ARMS)}
        yield split, content, records, [digest([q, a]) for q, a, _ in low]


def init_render_worker(tokenizer_path, threads, eos_id, eos):
    global _worker_tokenizer, _worker_eos_id, _worker_eos
    # Only the coordinator handles terminal Ctrl-C and closes the worker pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    from tokenizers import Tokenizer
    _worker_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    _worker_tokenizer.no_padding()
    _worker_tokenizer.no_truncation()
    _worker_eos_id, _worker_eos = eos_id, eos


def render_in_worker(batch, tolerance):
    return list(render_batch(batch, _worker_tokenizer, _worker_eos_id, _worker_eos, tolerance))


class Totals:
    def __init__(self):
        self.sources = Counter()
        self.tokens = {s: Counter() for s in ("train", "validation")}
        self.order = {s: hashlib.sha256() for s in self.tokens}

    def done(self, target):
        return self.tokens["train"]["raw"] >= target and self.sources["validation"] > 0

    def add(self, ledger):
        split = ledger["split"]
        self.sources[split] += 1
        self.tokens[split].update(ledger["tokens"])
        self.order[split].update((ledger["source_id"] + "\n").encode())


def file_info(path):
    return {"sha256": file_hash(path), "bytes": path.stat().st_size}


def process_shard(args, root, work, path, number, tokenizer, eos_id, eos, seen_ids, seen_content, totals, pool=None):
    """A whole input shard is the commit boundary; an interrupted shard is replayed."""
    names = {arm: {split: f"{arm}/{split}/part-{number:05d}.jsonl"
                  for split in totals.tokens} for arm in ARMS}
    ledger_name, ids_name = f"_state/sources-{number:05d}.jsonl", f"_state/ids-{number:05d}.bin"
    counts, files, hashes, sizes, batch, chars = Counter(), {}, {}, Counter(), [], 0
    started = time.monotonic()
    pending = deque()
    with ExitStack() as stack:
        (work / "_state").mkdir(exist_ok=True)
        ids_file = stack.enter_context((work / ids_name).open("wb"))
        ledger_file = stack.enter_context((work / ledger_name).open("w"))

        def consume(rendered):
            for split, content, records, pairs in rendered:
                if totals.done(args.raw_token_budget):
                    break
                if content in seen_content:
                    counts["already_selected_content_skipped"] += 1
                    continue
                if split == "train" and totals.tokens["train"]["raw"] >= args.raw_token_budget:
                    continue
                seen_content.add(content)
                ledger = {"source_id": records["raw"]["source_id"], "content": content.hex(), "split": split,
                          "tokens": {a: r["token_count"] for a, r in records.items()}, "pair_hashes": pairs}
                for arm, record in records.items():
                    name = names[arm][split]
                    if name not in files:
                        (work / name).parent.mkdir(parents=True, exist_ok=True)
                        files[name] = stack.enter_context((work / name).open("wb"))
                        hashes[name] = hashlib.sha256()
                    line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
                    # Equality after JSON serialization proves that re-tokenization
                    # receives the exact original string, including all boundaries.
                    if json.loads(line)["text"] != record["text"]:
                        raise ValueError("JSON serialization changed source text")
                    files[name].write(line)
                    hashes[name].update(line)
                    sizes[name] += len(line)
                ledger_file.write(json.dumps(ledger) + "\n")
                totals.add(ledger)

        def drain():
            future = pending.popleft()
            if totals.done(args.raw_token_budget):
                future.cancel()
            else:
                consume(future.result())

        def flush():
            if pool is None:
                consume(render_batch(batch, tokenizer, eos_id, eos, args.sft_token_tolerance))
            elif batch and not totals.done(args.raw_token_budget):
                # Results are consumed in input order, regardless of completion
                # order. Bound queued input/output to two batches per worker.
                pending.append(pool.submit(render_in_worker, list(batch), args.sft_token_tolerance))
                if len(pending) >= args.workers * 2:
                    drain()
            batch.clear()

        for sid, raw, pairs in documents(path, seen_ids, ids_file, counts):
            if not totals.done(args.raw_token_budget) and raw.strip() and len(pairs) >= 2:
                content = bytes.fromhex(digest(" ".join(raw.split()).casefold()))
                split = split_for("text:" + content.hex(), args.seed, args.validation_fraction)
                if content in seen_content:
                    counts["already_selected_content_skipped"] += 1
                elif not (split == "train" and totals.tokens["train"]["raw"] >= args.raw_token_budget):
                    batch.append((sid, raw, pairs, content, split))
                    chars += len(raw) + sum(len(q) + len(a) for q, a, _ in pairs)
            if len(batch) >= args.batch_docs or chars >= args.batch_chars:
                flush()
                chars = 0
            if counts["documents"] % 10000 == 0:
                log(phase="processing_shard", shard=number + 1, documents=counts["documents"],
                    raw_train_tokens=totals.tokens["train"]["raw"], seconds=round(time.monotonic() - started, 1))
        if batch:
            flush()
        while pending:
            drain()
    metadata = {name: file_info(work / name) for name in (ledger_name, ids_name)}
    output_files = {name: {"sha256": h.hexdigest(), "bytes": sizes[name]} for name, h in hashes.items()}
    for name in (*metadata, *output_files):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(work / name, root / name)
    return {"metadata": metadata, "files": output_files, "counts": dict(counts), "source_policy": SOURCE_POLICY}


def signed(value):
    return {**value, "fingerprint": digest(value)}


def read_signed(path):
    value = json.loads(path.read_text())
    if value["fingerprint"] != digest({k: v for k, v in value.items() if k != "fingerprint"}):
        raise ValueError(f"Metadata fingerprint mismatch: {path}")
    return value


def restore(receipt, root, store, seen_ids, seen_content, totals):
    for name, expected in receipt["metadata"].items():
        if file_info(root / name) != expected:
            raise ValueError(f"Resume metadata changed: {name}")
        if name.endswith(".bin"):
            with (root / name).open("rb") as handle:
                while key := handle.read(32):
                    if len(key) != 32 or key in seen_ids:
                        raise ValueError("Repeated source ID or truncated source fingerprints in resume state")
                    seen_ids.add(key)
        else:
            with (root / name).open() as handle:
                for line in handle:
                    row = json.loads(line)
                    key = bytes.fromhex(row["content"])
                    if key in seen_content:
                        raise ValueError("Repeated selected content in resume state")
                    seen_content.add(key)
                    totals.add(row)
    for name, info in receipt["files"].items():
        store.verify(name, info)
    store.prune(receipt["files"])


def assets(args, root, store):
    from tokenizers import Tokenizer
    path = root / "_state/assets.json"
    if path.is_file():
        saved = read_signed(path)
        for name, info in saved["files"].items():
            if file_info(root / name) != info:
                raise ValueError(f"Tokenizer/architecture changed: {name}")
    else:
        from transformers import AutoConfig, AutoTokenizer
        fast = configure_chat_tokenizer(AutoTokenizer.from_pretrained(args.model, revision=args.model_revision, use_fast=True))
        if not fast.is_fast or fast.eos_token_id is None:
            raise ValueError("Requires a fast tokenizer with EOS and existing ChatML special tokens")
        fast.save_pretrained(root / "assets/tokenizer")
        AutoConfig.from_pretrained(args.model, revision=args.model_revision).save_pretrained(root / "assets/architecture")
        files = {p.relative_to(root).as_posix(): file_info(p) for p in (root / "assets").rglob("*") if p.is_file()}
        saved = signed({"files": files, "eos": fast.eos_token, "eos_id": fast.eos_token_id})
        atomic_json(path, saved)
    for name, info in saved["files"].items():
        store.publish(name, info)
    tokenizer = Tokenizer.from_file(str(root / "assets/tokenizer/tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer, saved


def build(args, s3_client=None):
    if min(args.raw_token_budget, args.max_shards, args.batch_docs, args.batch_chars, args.tokenizer_threads, args.workers) < 1:
        raise ValueError("Budgets, shard limits, batches, and tokenizer threads must be positive")
    if not 0 < args.validation_fraction < 1 or not 0 < args.sft_token_tolerance < 1:
        raise ValueError("Validation fraction and tolerance must be between zero and one")
    root = Path(args.output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".stream.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another direct builder owns this output directory") from None
        return build_locked(args, root, s3_client)


def build_locked(args, root, s3_client):
    state = root / "stream-plan.json"
    if not state.exists() and any(p.name not in (".stream.lock", "_cache", "_tmp") for p in root.iterdir()):
        raise ValueError("Use a new output directory; this builder cannot resume SQLite/binary corpora")
    for name, relative in {"HF_HOME": "_cache", "HF_HUB_CACHE": "_cache/hub",
                           "HF_XET_CACHE": "_cache/xet", "HF_ASSETS_CACHE": "_cache/assets", "TMPDIR": "_tmp"}.items():
        (root / relative).mkdir(exist_ok=True, parents=True)
        os.environ[name] = str(root / relative)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(args.tokenizer_threads)
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    from huggingface_hub import HfApi
    if args.local_parquet:
        shards = sorted(str(Path(p).expanduser().resolve()) for p in args.local_parquet)
    else:
        shards = sorted(p for p in HfApi().list_repo_files(DATASET, repo_type="dataset", revision=args.dataset_revision)
                        if p.startswith("data/train-") and p.endswith(".parquet"))
        random.Random(args.seed).shuffle(shards)
    shards = shards[:args.max_shards]
    if not shards:
        raise ValueError("No input shards")
    settings = dict(version=1, raw_token_budget=args.raw_token_budget, model=args.model,
                    model_revision=args.model_revision, dataset_revision=args.dataset_revision,
                    seed=args.seed, validation_fraction=args.validation_fraction, tolerance=args.sft_token_tolerance,
                    local_parquet=bool(args.local_parquet), s3_output=args.s3_output)
    if state.exists():
        plan = read_signed(state)
        if plan["settings"] != settings or shards[:len(plan["shards"])] != plan["shards"]:
            raise ValueError("Resume settings changed; only extending the same shard prefix is supported")
        if (root / "manifest.json").exists() and shards != plan["shards"]:
            raise ValueError("Completed corpus is immutable")
    else:
        plan = {"run_id": str(uuid.uuid4())}
    plan = signed({"run_id": plan["run_id"], "settings": settings, "shards": shards})
    atomic_json(state, plan)
    (root / "_state").mkdir(exist_ok=True)
    store = OutputStore(root, args.s3_output, s3_client)
    store.claim(plan)
    tokenizer, metadata = assets(args, root, store)
    log(phase="parallelism", workers=args.workers, tokenizer_threads_per_worker=args.tokenizer_threads,
        max_pending_batches=args.workers * 2)
    with ExitStack() as stack:
        pool = None
        if args.workers > 1:
            pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=init_render_worker, initargs=(root / "assets/tokenizer/tokenizer.json",
                    args.tokenizer_threads, metadata["eos_id"], metadata["eos"]))
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        return build_shards(args, root, store, tokenizer, metadata, shards, pool)


def build_shards(args, root, store, tokenizer, metadata, shards, pool):
    from huggingface_hub import hf_hub_download

    seen_ids, seen_content, totals = set(), set(), Totals()
    files, inputs, counts = dict(metadata["files"]), [], Counter()
    policy_start = None
    started = time.monotonic()
    work = root / "_working"
    if work.exists():
        shutil.rmtree(work)
    for number, shard in enumerate(shards):
        receipt_path = root / f"_state/part-{number:05d}.json"
        if receipt_path.exists():
            receipt = read_signed(receipt_path)
            if receipt["input"]["path"] != shard:
                raise ValueError("Resume input order changed")
            if args.local_parquet and file_hash(shard) != receipt["input"]["sha256"]:
                raise ValueError(f"Local input changed: {shard}")
            restore(receipt, root, store, seen_ids, seen_content, totals)
            log(phase="reused_shard", shard=number + 1, sources=sum(totals.sources.values()),
                raw_train_tokens=totals.tokens["train"]["raw"])
        else:
            work.mkdir()
            try:
                log(phase="reading_shard" if args.local_parquet else "downloading", shard=number + 1,
                    total_shards=len(shards), file=shard)
                path = shard if args.local_parquet else hf_hub_download(DATASET, shard, repo_type="dataset",
                    revision=args.dataset_revision, local_dir=work / "download")
                input_hash = file_hash(path)
                receipt = process_shard(args, root, work, path, number, tokenizer, metadata["eos_id"],
                                        metadata["eos"], seen_ids, seen_content, totals, pool)
                receipt["input"] = {"path": shard, "sha256": input_hash}
                for name, info in receipt["files"].items():
                    store.publish(name, info)
                atomic_json(receipt_path, signed(receipt))
                store.prune(receipt["files"])
            finally:
                shutil.rmtree(work)
            log(phase="completed_jsonl_shard", shard=number + 1, sources=sum(totals.sources.values()),
                train_tokens=dict(totals.tokens["train"]), counts=receipt["counts"],
                seconds=round(time.monotonic() - started, 1))
        if receipt.get("source_policy") == SOURCE_POLICY and policy_start is None:
            policy_start = number + 1
        files.update(receipt["files"])
        inputs.append(receipt["input"])
        counts.update(receipt["counts"])
        if totals.done(args.raw_token_budget):
            break
    if not totals.done(args.raw_token_budget):
        raise ValueError(f"Only {totals.tokens['train']['raw']:,}/{args.raw_token_budget:,} raw training tokens, "
                         f"with {totals.sources['validation']} validation sources. Increase --max-shards and rerun.")
    manifest = signed({"schema": "pretraining_jsonl_v1", "arms": list(ARMS), "model": args.model,
        "model_revision": args.model_revision, "dataset": "local_parquet" if args.local_parquet else DATASET,
        "dataset_revision": args.dataset_revision, "shards": inputs, "counts": dict(counts),
        "source_counts": dict(totals.sources), "tokens": {s: dict(t) for s, t in totals.tokens.items()},
        "source_order_sha256": {s: h.hexdigest() for s, h in totals.order.items()},
        "selection": {"method": "shard_order_plain_brackets_chatml", "token_budget": args.raw_token_budget,
            "raw_budget_overshoot": totals.tokens["train"]["raw"] - args.raw_token_budget, "whole_documents": True,
            "train_tokens": dict(totals.tokens["train"]), "seed": args.seed, "validation_fraction": args.validation_fraction,
            "sft_token_tolerance": args.sft_token_tolerance, "requires_both_plain_brackets": True,
            "order": "seeded shard order, then source order within shard",
            "deduplication": "first qualifying normalized raw content; split by content hash",
            **({"source_policy": SOURCE_POLICY, "source_policy_applied_from_shard": policy_start,
                "source_id_role": "provenance; document identity is normalized raw content"} if policy_start is not None else {}),
            "grouping_checks": ("within-shard source groups merged; cross-shard occurrences considered independently; "
                                "first qualifying normalized raw content retained; missing raw skipped; conflicting raw rejected"
                                if policy_start is not None else
                                "all within-shard groups merged by source ID before pair selection; conflicting raw text rejected; "
                                "disjoint IDs across consumed shards only"
                                if counts["noncontiguous_sources_merged"] else
                                "raw text present; identical within-shard groups skipped after raw/pair verification; "
                                "changed groups rejected; disjoint IDs across consumed shards only"
                                if counts["identical_source_groups_skipped"] else
                                "contiguous IDs, raw text present, and disjoint IDs across consumed shards only")},
        "formatting": {"sft": "chatml", "chat_template": CHAT_TEMPLATE, "add_generation_prompt": False,
                       "raw": "original text plus EOS", "vocabulary_changed": False},
        "token_roundtrip_verified": True,
        "verification": "JSON text equals the original rendered string used to compute token IDs; no token decoding",
        "quality_filter": "unjudged; complete plain-text brackets required before ChatML rendering",
        "files": {n: i["sha256"] for n, i in files.items()}, "file_sizes": {n: i["bytes"] for n, i in files.items()},
        "training_policy": {"add_bos_token": False, "add_eos_token": False, "packing_strategy": "wrapped",
                            "loss": "full_sequence", "num_train_epochs": 1}})
    if (root / "manifest.json").exists() and read_signed(root / "manifest.json") != manifest:
        raise ValueError("Completed manifest differs from verified shard receipts")
    store.complete(manifest)
    atomic_json(root / "manifest.json", manifest)
    log(phase="complete", output=args.s3_output or str(root), tokens=manifest["tokens"],
        source_counts=manifest["source_counts"], seconds=round(time.monotonic() - started, 1))
    return manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="New local output/state directory; rerun to resume")
    p.add_argument("--raw-token-budget", type=int, default=50_000_000_000)
    p.add_argument("--max-shards", type=int, default=2000, help="Ceiling; stop when the raw target is met")
    p.add_argument("--workers", type=int, default=1, help="Processes for document tokenization/pair selection; safe to change on resume")
    p.add_argument("--tokenizer-threads", type=int, default=min(8, os.cpu_count() or 1), help="Rust threads per worker")
    p.add_argument("--batch-docs", type=int, default=256)
    p.add_argument("--batch-chars", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=0.02)
    p.add_argument("--sft-token-tolerance", type=float, default=0.1)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--model-revision", default=MODEL_REVISION)
    p.add_argument("--dataset-revision", default=DATASET_REVISION)
    p.add_argument("--local-parquet", nargs="+")
    p.add_argument("--s3-output", help="New s3://bucket/prefix; upload each completed shard and evict local JSONLs")
    return p


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        build(parser().parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
