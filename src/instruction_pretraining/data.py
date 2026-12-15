"""Matched-source token schedules, independent of world size and arm."""
import json
import math
from pathlib import Path
import random

import numpy as np

from .common import ARMS, digest, file_hash


class Corpus:
    def __init__(self, path, verify=True):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        manifest = dict(self.manifest)
        fingerprint = manifest.pop("fingerprint")
        if digest(manifest) != fingerprint:
            raise ValueError("Manifest fingerprint mismatch")
        if verify:
            for name, expected in self.manifest["files"].items():
                if file_hash(self.path / name) != expected:
                    raise ValueError(f"Corpus changed: {name}")
        self.rows = [json.loads(line) for line in (self.path / "sources.jsonl").read_text().splitlines()]
        self.arms = tuple(self.manifest.get("arms", ARMS))
        self.streams = {arm: np.memmap(self.path / f"{arm}.bin", dtype="<u4", mode="r") for arm in self.arms}

    def block(self, row, arm, occurrence, length, active=None):
        """Return L inputs and L next-token targets, with one overlapping context token.

        Per-source streams contain EOS boundaries. Blocks never mix source IDs.
        Cycling spends identical tokens per source but can repeat shorter renderings.
        No padding is counted toward the budget. All real targets receive unit loss.
        """
        active = length if active is None else active
        info = row[arm]
        positions = (occurrence * length + np.arange(active + 1)) % info["length"]
        tokens = self.streams[arm][info["offset"] + positions].astype(np.int64)
        inputs = np.zeros(length, dtype=np.int64)
        labels = np.full(length, -100, dtype=np.int64)
        mask = np.zeros(length, dtype=np.int64)
        if active:
            inputs[:active], labels[:active], mask[:active] = tokens[:-1], tokens[1:], 1
        else:
            mask[0] = 1  # finite dummy forward for ranks with no final-batch tokens
        return inputs, labels, mask


class SourceSchedule:
    def __init__(self, rows, seed):
        if not rows:
            raise ValueError("Empty source pool")
        self.rows, self.seed = rows, seed
        self.epoch, self.order = None, None

    def at(self, block):
        epoch, slot = divmod(block, len(self.rows))
        if epoch != self.epoch:
            self.order = list(range(len(self.rows)))
            random.Random(self.seed + epoch).shuffle(self.order)
            self.epoch = epoch
        return self.rows[self.order[slot]], epoch

    def exposure(self, tokens, context):
        blocks = math.ceil(tokens / context)
        cycles, remainder = divmod(blocks, len(self.rows))
        counts = np.full(len(self.rows), cycles, dtype=np.int64)
        if remainder:
            self.at(cycles * len(self.rows))
            counts[self.order[:remainder]] += 1
        allocations = counts * context
        if tokens % context:
            self.at(blocks - 1)
            allocations[self.order[(blocks - 1) % len(self.rows)]] -= context - tokens % context
        result = {"seen_sources": int((allocations > 0).sum()), "total_sources": len(self.rows),
                  "min_source_tokens": int(allocations.min()), "max_source_tokens": int(allocations.max()),
                  "allocated_tokens": int(allocations.sum()), "allocation_hash": digest(allocations.tolist())}
        for arm in ARMS:
            lengths = np.array([row[arm]["length"] for row in self.rows])
            result[arm] = {"mean_stream_passes": float(np.mean(allocations / lengths)),
                           "max_stream_passes": float(np.max(allocations / lengths)),
                           "sources_with_unseen_stream_tail": int(((allocations < lengths) & (allocations > 0)).sum())}
        return result


class RawTokenSchedule:
    """One raw pass, with the same per-document token quotas in every arm.

    Documents are shuffled once. Blocks pack consecutive documents, so short
    documents do not cause padding or change the global batch token count.
    """
    def __init__(self, rows, seed):
        self.rows = rows
        if not rows or any(not 0 < r.get("training_tokens", 0) <= r["raw"]["length"] for r in rows):
            raise ValueError("raw_once requires a corpus prepared with a raw token budget")
        self.order = list(range(len(rows)))
        random.Random(seed).shuffle(self.order)
        self.quotas = np.array([rows[i]["training_tokens"] for i in self.order], dtype=np.int64)
        self.ends = np.cumsum(self.quotas)
        self.starts = self.ends - self.quotas
        self.budget = int(self.ends[-1])

    def segments(self, start, length):
        """Yield source, stream offset and token count for a packed block."""
        end = min(start + length, self.budget)
        slot = int(np.searchsorted(self.ends, start, side="right"))
        while start < end:
            count = min(end, int(self.ends[slot])) - start
            yield self.rows[self.order[slot]], start - int(self.starts[slot]), count
            start += count
            slot += 1

    def exposure(self, tokens, context):
        if not 0 <= tokens <= self.budget:
            raise ValueError("Exposure exceeds the prepared raw token budget")
        ordered = np.clip(tokens - self.starts, 0, self.quotas)
        allocations = np.empty(len(self.rows), dtype=np.int64)
        allocations[self.order] = ordered
        result = {"seen_sources": int((allocations > 0).sum()), "total_sources": len(self.rows),
                  "min_source_tokens": int(allocations.min()), "max_source_tokens": int(allocations.max()),
                  "allocated_tokens": int(allocations.sum()), "allocation_hash": digest(allocations.tolist())}
        for arm in ARMS:
            lengths = np.array([r[arm]["length"] for r in self.rows])
            result[arm] = {"mean_stream_passes": float(np.mean(allocations / lengths)),
                           "max_stream_passes": float(np.max(allocations / lengths)),
                           "sources_with_unseen_stream_tail": int(((allocations < lengths) & (allocations > 0)).sum()),
                           "repeated_tokens": int(np.maximum(allocations - lengths, 0).sum()),
                           "unseen_tokens": int(np.maximum(lengths - allocations, 0).sum())}
        return result


class SinglePassSchedule(RawTokenSchedule):
    """Shared document order; each arm reads its own complete streams once."""
    def __init__(self, rows, seed, arm):
        if not rows or any(r[arm]["length"] <= 0 for r in rows):
            raise ValueError("Single-pass streams must be nonempty")
        self.rows, self.arm = rows, arm
        self.order = list(range(len(rows)))
        random.Random(seed).shuffle(self.order)
        self.quotas = np.array([rows[i][arm]["length"] for i in self.order], dtype=np.int64)
        self.ends = np.cumsum(self.quotas)
        self.starts = self.ends - self.quotas
        self.budget = int(self.ends[-1])

    def exposure(self, tokens, context):
        if not 0 <= tokens <= self.budget:
            raise ValueError("Exposure exceeds the single-pass budget")
        ordered = np.clip(tokens - self.starts, 0, self.quotas)
        allocations = np.empty(len(self.rows), dtype=np.int64)
        allocations[self.order] = ordered
        return {"arm": self.arm, "seen_sources": int((ordered > 0).sum()),
                "completed_sources": int((ordered == self.quotas).sum()),
                "total_sources": len(self.rows), "allocated_tokens": int(ordered.sum()),
                "min_source_tokens": int(ordered.min()), "max_source_tokens": int(ordered.max()),
                "allocation_hash": digest(allocations.tolist()),
                "source_order_hash": digest([self.rows[i]["source_id"] for i in self.order]),
                "repeated_tokens": 0, "unseen_tokens": self.budget - tokens}


def training_schedule(corpus, seed, sampling, budget, arm="raw"):
    rows = [r for r in corpus.rows if r["split"] == "train"]
    if arm not in corpus.arms:
        raise ValueError(f"Arm {arm} is absent from corpus: {corpus.arms}")
    if sampling == "single_pass":
        schedule = SinglePassSchedule(rows, seed, arm)
        if budget != schedule.budget:
            raise ValueError(f"single_pass budget must equal all {schedule.budget} {arm} tokens")
        return schedule
    if corpus.manifest.get("selection", {}).get("method") in ("sft_brackets", "chat_reformatted_pairs"):
        raise ValueError("Matched SFT corpora require single_pass sampling")
    if sampling == "source_balanced":
        return SourceSchedule(rows, seed)
    if sampling != "raw_once":
        raise ValueError("paired_sampling must be source_balanced, raw_once or single_pass")
    selection = corpus.manifest.get("selection", {})
    schedule = RawTokenSchedule(rows, seed)
    if selection.get("method") != "raw_token_budget" or selection.get("token_budget") != budget or schedule.budget != budget:
        raise ValueError("raw_once training budget must match the prepared corpus token budget")
    return schedule
