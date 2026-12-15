# Direct JSONL data preparation

The default build-corpus command now processes one Parquet shard at a time and
writes **raw and SFT-low JSONLs directly**. It does not use SQLite, token-stream
binaries, a ChatML conversion pass, or a separate JSONL export pass.
This is the only supported data-preparation pipeline.

## Run with limited local disk

Install the checkout on the machine running preparation:

~~~bash
python -m pip install -e '.[data]'
build-corpus \
  --output ./corpus-50b-state \
  --raw-token-budget 50000000000 \
  --max-shards 2000 \
  --workers 8 \
  --tokenizer-threads 2 \
  --s3-output s3://YOUR-BUCKET/instruction-pretraining/stream-50b-v1
~~~

For a first build, use a new local directory and a new S3 prefix. For an existing
direct build, retain both paths when resuming. AWS access uses the normal
credentials/profile environment. No SageMaker job or NVMe disk is required.
Equivalent entry point: python -m instruction_pretraining.stream_jsonl.

Each input shard is downloaded, validated, tokenized in batches, and written
as raw/SFT-low train/validation JSONL files. Uploads must succeed and their S3
sizes/SHA256 metadata must match before a completion receipt is committed and
local JSONLs are removed. Interrupted uploads replay the current input shard.
The final manifest is published only after the raw token target and nonempty
validation set are satisfied. MAX_SHARDS is a ceiling, not a required download
count; unused input shards are not downloaded.

Retain the local state directory: it contains the resume plan, selected-source
provenance, tokenizer assets, and source-ID fingerprints. S3 mode is not a fully
stateless runner and cannot reconstruct a lost local state directory. An
ownership marker rejects attempts to overwrite an unrelated S3 prefix.

Local disk use is one current download/output shard plus caches and growing
resume metadata, rather than all source text and final JSONLs. The metadata can
still reach many GB at 50B tokens. In-memory source/content fingerprint sets also
grow with the number of documents; use a high-memory CPU machine, potentially
tens of GB of RAM for a full run. This is not a constant-memory algorithm.

## Local-only output

Omit --s3-output to keep all final JSONLs locally:

~~~bash
build-corpus --output /path/to/disk/corpus-50b --raw-token-budget 50000000000
~~~

Allow roughly 500 GB for two final arms based on the earlier export, plus input
scratch, metadata and caches; this is a projection, not a measured 50B size.
The final manifest is directly under the output directory (no jsonl/ subfolder):

~~~text
corpus-50b/
  raw/train/part-*.jsonl
  raw/validation/part-*.jsonl
  sft_low/train/part-*.jsonl
  sft_low/validation/part-*.jsonl
  assets/tokenizer/
  assets/architecture/
  manifest.json
  stream-plan.json          # retain for resume
  _state/                  # receipts and source fingerprints/provenance
~~~

In S3 mode, the same training files live under the S3 prefix; the local JSONLs
are evicted after successful publication. Every record contains source_id, text,
and token_count. Newlines are JSON-escaped into one physical line per record.

## Selection and validation

The raw budget excludes validation and retains the whole last raw document.
Source order is seeded shard order followed by document order in each shard.
This differs from the previous global SQLite sort, so it produces a new source
selection. Do not claim identity with the previous corpus.

The per-document pair rule is unchanged: both lower and higher complete-pair
subsets must exist within the original plain Question/Answer ±10% brackets.
Only the low subset is rendered/exported. ChatML overhead can make its final
length exceed raw. The existing ChatML template and tokenizer vocabulary are
retained; no generation prompt or extra EOS is appended to SFT text.
Raw is original text plus EOS. Original strings are tokenized directly, and JSON
serialization is checked to preserve those strings; no lossy token decoding or
text-recovery database is involved.

Duplicate pairs within a source are removed. The first qualifying occurrence of
normalized raw content is selected. Train/validation assignment uses the same
seeded normalized-content hash as before, so exact content duplicates retain
split assignments when seed and fraction are unchanged. Near duplicates are not
identified. These data remain unjudged and filtered by bracket eligibility.

Before processing a shard, the builder scans its source-ID column to locate
sources split across separate row groups. It gathers those sources' rows,
requires consistent raw text, and combines all distinct question/answer pairs
before bracket selection. Each source is emitted once at its first occurrence;
duplicate pairs retain their first template label. Ordinary contiguous sources
continue through the streaming pass. This adds a small ID scan and retains text
only for split sources, rather than the entire shard.

Merges are logged as merged_noncontiguous_sources and counted in the manifest.
Across shards, each occurrence is considered independently. Keep the first
occurrence whose complete within-shard pair set satisfies both plain brackets.
Once normalized raw content is selected, later copies and their additional pairs
are skipped. An earlier occurrence without raw text or qualifying pairs does not
prevent a later occurrence from qualifying. Pairs are not combined across shards.
Source IDs are provenance; normalized raw content defines document identity and
train/validation assignment. Different IDs with the same content are deduplicated
by the same rule.

Cross-shard repeats no longer stop the build. Completion logs include counters
for cross_shard_source_occurrences, already_selected_content_skipped and
sources_without_raw_skipped. Conflicting raw text within a shard, corrupt resume
files, and failed downloads/uploads can still stop it. Rerun after resolving
such failures to reuse completed shards.

The policy is recorded in each new shard receipt and the final manifest, including
the first shard where it applied. Existing completed shards are reused unchanged;
the old stricter checks guaranteed they had no unresolved cross-shard repeats.
No complete global collection of every document's available Q&A is claimed.

## Resume

Rerun the same command. Completed input shards and output receipts are verified
and reused; a partially processed input shard is replayed. The token budget,
seed, model/dataset revisions, tolerance, validation split and S3 destination
must remain fixed. Batch size, worker count and tokenizer-thread count may change.
If the candidate pool is insufficient, increase --max-shards and rerun, retaining
the same seeded shard prefix. Local inputs are supported with --local-parquet
FILE...; consumed local inputs are rehashed on resume.

A busy lock means another process owns this output; do not delete the lock file.
Keep the process running until completion or interrupt it before resuming.
Do not stop an instance with temporary storage before its local resume state is
preserved or the full build is complete.

## Parallel processing and upgrading an existing direct build

--workers controls processes for document tokenization and pair selection.
--tokenizer-threads controls Rust threads **per worker**. Start with
--workers 8 --tokenizer-threads 2 on a machine with at least 16 available CPUs;
keep their product within the available CPU budget. The default is one worker.

The coordinator reads one input shard at a time, checks duplicates, consumes
results in input order, and writes/uploads JSONLs. At most two batches per
worker are pending. More workers increase RAM use but do not multiply downloaded
Parquet files. Downloads, grouping, output writing and uploads remain serial,
so speedup will not scale directly with worker count.

To upgrade a running direct build:

1. Interrupt the current command with Ctrl-C, preferably just after a
   completed_jsonl_shard message, and wait for it to exit.
2. Extract the updated bundle and run python -m pip install -e '.[data]' from
   its directory, using the same Python environment as the build.
3. Rerun your existing build-corpus command, retaining the exact --output,
   --s3-output and selection settings. Add --workers 8 and replace the old
   --tokenizer-threads value with 2.

Completed shards are reused; only an incomplete current shard is replayed.
This update needs no fresh corpus directory or S3 prefix. Keep the local state.
Parallel results preserve the sequential selection and output order. Progress
counters may advance unevenly while batches are pending.

## Code and training

The command uses stream_jsonl.py plus stream_storage.py, brackets.py,
chat_format.py, common.py and corpus_io.py. The old SQLite preparation,
conversion, recovery and export scripts have been removed. Existing direct
builds resume with the same command and state directory. Old SQLite state
cannot be resumed by this builder.

For training, use the new manifest and regenerate recipes with RAW_TARGET set
to 50_000_000_000. In S3 mode, set JSONL_S3_URI to the completed prefix and skip
local upload. In local mode, JSONL_DIR is the output directory itself. The Nova
launcher accepts both arms and derives validation channels from the manifest.
Use full-sequence loss and disable additional BOS/EOS insertion or chat templating.

## Local sample benchmark

A saved real-data extract with 66,998 rows / 22,343 source documents produced
2,900,614 raw training tokens and 2,827,660 SFT-low training tokens (plus
validation). On a 12-logical-CPU local machine:

| Workers | Threads per worker | Processing seconds | Build wall seconds |
| --- | --- | --- | --- |
| 1 | 8 | 11.7 | 16.76 |
| 4 | 2 | 8.6 | 12.95 |
| 8 | 2 | 7.3 | 13.11 |

All manifests and output file hashes matched. Eight workers reduced processing
time by about 1.6x; process startup narrowed the wall-time improvement on this
small sample. This excludes network downloads and S3 uploads, uses a local
filesystem rather than Studio EBS, and is not a full-scale ETA. Studio speedup
must be measured over complete shards. Details:
artifacts/parallel-jsonl-benchmark/timing.json.
