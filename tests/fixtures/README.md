# Training compatibility fixtures

legacy_training_corpora.zip contains tiny synthetic corpora captured before the
SQLite builder was removed: source-balanced, raw-once and bracketed variants.
They preserve the binary training adapter's regression tests without retaining
a second preparation implementation. The archive contains only configuration,
tokenizer assets, token streams and manifests, not SQLite databases or code.
conftest.py extracts each fixture into a temporary directory and sets the local
model path in the training recipe and corpus identity metadata. New JSONL training tests use the direct
builder and synthetic Parquet inputs instead.
