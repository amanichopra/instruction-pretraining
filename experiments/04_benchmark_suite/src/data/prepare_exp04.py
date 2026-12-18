"""Training streams for experiment 04's new pretraining methods.

Both are written as aligned 1,024-token blocks, so a block is exactly one training window
(src/data/loader.py reads tokens[1024 i : 1024 i + 1025]). Token 0 of every block is EOS and
masked; padding is EOS and masked; everything else has mask 1. Train with
--loss-on-completion-only so the mask applies.

  D  "ipt" (Instruction Pre-Training, arXiv:2406.14491): each source document followed IN THE
     SAME WINDOW by its own FineInstructions pairs:
        {document}\\n\\nInstruction: {q1}\\n\\nAnswer: {a1}\\n\\nInstruction: {q2} ... <eos>
     Pairs are added while they fit in 512 tokens; the document is truncated to fill the rest.
     Same documents and pairs (judge score >= 4) as arms A and B.

  E  "mix" (unified training, arXiv:2610.40564): one stream, constant mixture over all of
     pretraining: 50% raw windows (arm A's data), 45% instruction windows (arm B's data),
     5% task data = generative multiple choice from the TRAIN splits of the 8 RL tasks
     (0-3 shots, gold letter), half in the Instruction:/Answer: template, half plain.
     MMLU, HellaSwag, WinoGrande and GSM8K are never included (held out).

  python src/data/prepare_exp04.py ipt --out data/tokens24/ipt.train --n-shards 24
  python src/data/prepare_exp04.py mix --out data/tokens24/mix.train --blocks 2700000
"""
import argparse, json, multiprocessing as mp, os, random, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
B = 1024
PAIR_BUDGET = 512
TOK_ID = "HuggingFaceTB/SmolLM2-135M"


class BlockWriter:
    def __init__(self, path, eos):
        self.fb = open(path + ".bin", "wb"); self.fm = open(path + ".mask", "wb")
        self.eos = eos; self.n = 0; self.real = 0
        self.cur = [eos]; self.msk = [0]

    def add(self, ids, mask=None):
        """append one unit (<= B-1 tokens, ends with eos); starts a new block if it doesn't fit."""
        assert len(ids) <= B - 1
        if len(self.cur) + len(ids) > B:
            self.close_block()
        self.cur += ids
        self.msk += mask if mask is not None else [1] * len(ids)

    def add_block(self, ids):
        """a full raw window of B tokens (token 0 masked)."""
        if len(self.cur) > 1:
            self.close_block()
        a = np.asarray(ids, dtype=np.uint16); m = np.ones(B, dtype=np.uint8); m[0] = 0
        a.tofile(self.fb); m.tofile(self.fm); self.n += 1; self.real += B - 1
        self.cur, self.msk = [self.eos], [0]

    def close_block(self):
        pad = B - len(self.cur)
        self.real += sum(self.msk)
        a = np.asarray(self.cur + [self.eos] * pad, dtype=np.uint16)
        m = np.asarray(self.msk + [0] * pad, dtype=np.uint8)
        a.tofile(self.fb); m.tofile(self.fm); self.n += 1
        self.cur, self.msk = [self.eos], [0]

    def finish(self):
        if len(self.cur) > 1:
            self.close_block()
        self.fb.close(); self.fm.close()


def judge_path(shard):
    idx = os.path.basename(shard).split("-")[1]
    return os.path.join(os.path.dirname(shard), f"judge-{idx}-_-02733.json")


def ipt_worker(task):
    shard, out = task
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_ID); eos = tok.eos_token_id
    scores = json.load(open(judge_path(shard)))
    pf = pq.ParquetFile(shard)
    w = BlockWriter(out, eos)
    st = dict(docs=0, pairs=0, doc_tok=0, pair_tok=0, docs_no_pair=0)
    groups, cur, off = [], None, 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["warc_record_id", "text", "instantiated_instruction", "answer"]).to_pydict()
        for wid, txt, q, a in zip(t["warc_record_id"], t["text"], t["instantiated_instruction"], t["answer"]):
            sc = scores[off]; off += 1
            if cur is None or wid != cur[0]:
                cur = [wid, txt, []]; groups.append(cur)
            if sc >= 4:
                cur[2].append((q or "", a or ""))
    groups = [g for g in groups if g[2]]           # same pool as arms A/B: >=1 pair with score >= 4
    for i in range(0, len(groups), 256):
        chunk = groups[i:i + 256]
        docs = tok([g[1] for g in chunk], add_special_tokens=False)["input_ids"]
        pair_txt = [[f"\n\nInstruction: {q}\n\nAnswer: {a}" for q, a in g[2]] for g in chunk]
        flat = [p for ps in pair_txt for p in ps]
        enc = tok(flat, add_special_tokens=False)["input_ids"] if flat else []
        k = 0
        for d, ps in zip(docs, pair_txt):
            pe = enc[k:k + len(ps)]; k += len(ps)
            chosen, n = [], 0
            for p in pe:
                if n + len(p) <= PAIR_BUDGET:
                    chosen.append(p); n += len(p)
            if not chosen:
                st["docs_no_pair"] += 1
            budget = B - 2 - n
            doc = d[:budget]
            ids = doc + [t for p in chosen for t in p] + [eos]
            w.add(ids)
            st["docs"] += 1; st["pairs"] += len(chosen); st["doc_tok"] += len(doc); st["pair_tok"] += n
    w.finish()
    st["blocks"] = w.n; st["real_tokens"] = w.real
    return st


def concat(parts, out):
    for ext in (".bin", ".mask"):
        with open(out + ext, "wb") as fo:
            for p in parts:
                with open(p + ext, "rb") as fi:
                    while c := fi.read(1 << 24):
                        fo.write(c)
                os.remove(p + ext)


def build_ipt(a):
    # training shards only: shard 2732 is the validation split (data/tokens/*.val.bin)
    shards = [os.path.join(ROOT, "data/raw", f"train-{i:05d}-of-02755.parquet") for i in range(a.n_shards)]
    assert all(os.path.exists(s) for s in shards), "missing shards; run src/data/download.py"
    tmp = a.out + ".tmp"; os.makedirs(tmp, exist_ok=True)
    tasks = [(s, os.path.join(tmp, os.path.basename(s))) for s in shards]
    t0 = time.time(); stats = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for st in pool.imap(ipt_worker, tasks):
            stats.append(st); print(len(stats), st, f"{(time.time()-t0)/60:.1f} min", flush=True)
    concat([t[1] for t in tasks], a.out); os.rmdir(tmp)
    tot = {k: sum(s[k] for s in stats) for k in stats[0]}
    tot["inst_token_frac"] = tot["pair_tok"] / max(tot["doc_tok"] + tot["pair_tok"], 1)
    return tot


def mc_units(tok, n_tokens, seed):
    from src.evaluation.suite import RL_TRAIN_TASKS, ctx_gen, gen_gold, load
    rng = random.Random(seed)
    pools = {t: load(t, "train") for t in RL_TRAIN_TASKS}
    made = 0
    while made < n_tokens:
        t = rng.choice(RL_TRAIN_TASKS); e = rng.choice(pools[t])
        fmt = rng.choice(["instruction", "plain"])
        shots = [ctx_gen(s, fmt) + " " + gen_gold(s) for s in rng.sample(pools[t], rng.randint(0, 3))]
        txt = "\n\n".join(shots + [ctx_gen(e, fmt)]) + " " + gen_gold(e)
        ids = tok(txt, add_special_tokens=False)["input_ids"][-(B - 2):] + [tok.eos_token_id]
        made += len(ids)
        yield ids


def build_mix(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_ID); eos = tok.eos_token_id
    rng = np.random.default_rng(a.seed)
    raw = np.memmap(os.path.join(ROOT, a.raw_bin), dtype=np.uint16, mode="r")
    ins = np.memmap(os.path.join(ROOT, a.inst_bin), dtype=np.uint16, mode="r")
    n_raw, n_ins = int(a.blocks * 0.50), int(a.blocks * 0.45)
    n_mc = a.blocks - n_raw - n_ins
    # write the three sources into separate files, then interleave blocks in a seeded order
    w_mc = BlockWriter(a.out + ".mc", eos)
    for ids in mc_units(tok, n_mc * (B - 1), a.seed):
        w_mc.add(ids)
        if w_mc.n >= n_mc:
            break
    w_mc.finish()
    mc = np.memmap(a.out + ".mc.bin", dtype=np.uint16, mode="r").reshape(-1, B)
    mcm = np.memmap(a.out + ".mc.mask", dtype=np.uint8, mode="r").reshape(-1, B)
    n_mc = mc.shape[0]
    ri = rng.choice((len(raw) - 1) // B, n_raw, replace=False)
    ii = rng.choice((len(ins) - 1) // B, n_ins, replace=False)
    src = np.concatenate([np.zeros(n_raw, np.int8), np.ones(n_ins, np.int8), np.full(n_mc, 2, np.int8)])
    idx = np.concatenate([ri, ii, np.arange(n_mc)])
    order = rng.permutation(len(src))
    full_m = np.ones(B, np.uint8); full_m[0] = 0
    with open(a.out + ".bin", "wb") as fb, open(a.out + ".mask", "wb") as fm:
        for j, o in enumerate(order):
            s, i = src[o], idx[o]
            if s == 2:
                np.asarray(mc[i]).tofile(fb); np.asarray(mcm[i]).tofile(fm)
            else:
                arr = raw if s == 0 else ins
                np.asarray(arr[i * B:(i + 1) * B]).tofile(fb); full_m.tofile(fm)
            if j % 200000 == 0:
                print(f"  {j}/{len(order)}", flush=True)
    del mc, mcm
    os.remove(a.out + ".mc.bin"); os.remove(a.out + ".mc.mask")
    return dict(blocks=len(order), raw_blocks=n_raw, inst_blocks=n_ins, mc_blocks=n_mc,
                mc_real_tokens=int(w_mc.real), real_tokens=int((n_raw + n_ins) * (B - 1) + w_mc.real))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["ipt", "mix"])
    p.add_argument("--out", required=True, help="path prefix; writes .bin .mask .meta.json")
    p.add_argument("--blocks", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--n-shards", type=int, default=24, help="train shards 0..n-1 (ipt)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw-bin", default="data/tokens24/pretrain.train.bin")
    p.add_argument("--inst-bin", default="data/tokens24/sft.train.bin")
    a = p.parse_args()
    a.out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    t0 = time.time()
    st = build_ipt(a) if a.kind == "ipt" else build_mix(a)
    n = os.path.getsize(a.out + ".bin") // 2
    meta = dict(kind=a.kind, dtype="uint16", total_tokens=n, block=B, tokenizer=TOK_ID, seed=a.seed,
                stats=st, build_seconds=round(time.time() - t0))
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    print("WROTE", a.out, json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
