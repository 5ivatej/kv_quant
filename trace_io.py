"""Read experiment traces and their archived gzip copies."""

import gzip
import json
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    if not path.exists() and path.suffix == ".jsonl":
        path = path.with_suffix(".jsonl.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)
