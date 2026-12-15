"""Atomic metadata writes and progress logging for the direct JSONL builder."""
import json
import os

from .common import write_json


def log(**fields):
    print(json.dumps(fields), flush=True)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)
