"""Verify an existing token pool or rebuild the seven training files from local pinned shards."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from rodeltanet.data_access import sha256_file, validate_manifest

MANIFEST = Path(__file__).resolve().parent / "configs/data_manifest.json"
MANIFEST_SHA = "a0cff6acfd19b853d48dd293aa79c0baf28318d337e7bd7fc0b88accd2d86cb7"


def verify(root, archive=False):
    if sha256_file(root / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Unexpected manifest. Use the pinned SlimPajama 16B pool.")
    m = validate_manifest(root, runtime_only=not archive)
    print("Verified", {k: v["num_windows"] for k, v in m["splits"].items()})


def encode(raw, m, tokenizer, seen, split):
    import pyarrow.parquet as pq

    source_ids = {s: int(i) for i, s in m["sources"].items()}
    for shard in m["corpus"]["shards"]:
        if shard["split"] != split:
            continue
        path = raw / shard["path"]
        if sha256_file(path) != shard["sha256"]:
            raise ValueError(f"Unexpected shard {path}")
        print("Packing", path.name, flush=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["text", "meta"]):
            texts, sources = [], []
            for doc in batch.to_pylist():
                text = doc["text"]
                if not text:
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                if seen.execute("INSERT OR IGNORE INTO docs VALUES (?)", (digest,)).rowcount:
                    texts.append(text)
                    sources.append(source_ids[doc["meta"]["redpajama_set_name"]])
            encodings = tokenizer.encode_batch(texts, add_special_tokens=True)
            for e, source in zip(encodings, sources, strict=True):
                ids = e.ids
                if not ids or ids[0] != 1 or max(ids) >= 32000:
                    raise ValueError("Expected the pinned BOS-only tokenizer")
                yield ids, source
        seen.commit()


def pack(root, info, stream):
    """Consume exactly the recorded document count. Discard truncated validation tails."""
    holdout = "sources_file" in info
    remaining = info["raw_tokens"]
    with ExitStack() as stack:

        def writer(entry):
            return stack.enter_context((root / entry["file"]).open("xb"))

        tokens = writer(info)
        if holdout:
            sources = writer(info["sources_file"])
            documents = writer(info["document_ids_file"])
        for doc_id in range(1, info["documents"] + 1):
            ids, source = next(stream)
            count = min(remaining, len(ids))
            if count == 0 or (not holdout and count != len(ids)):
                raise ValueError("Document boundaries differ from archived packing")
            tokens.write(np.asarray(ids[:count], dtype="<u2").tobytes())
            if holdout:
                sources.write(bytes([source]) * count)
                documents.write(np.full(count, doc_id, dtype="<u4").tobytes())
            remaining -= count
        if remaining:
            raise ValueError("Split ended before the recorded token budget")
        if holdout:
            n = info["padding_tokens"]
            tokens.write(bytes(2 * n))
            sources.write(bytes([255]) * n)
            documents.write(bytes(4 * n))
    for entry in [info] + [info[k] for k in ("sources_file", "document_ids_file") if k in info]:
        if sha256_file(root / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Packed bytes differ from the archived {entry['file']}")


def rebuild(raw, output):
    from tokenizers import Tokenizer

    if sha256_file(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Unexpected repository manifest")
    m = json.loads(MANIFEST.read_bytes())
    path = raw / "tokenizer.json"
    if sha256_file(path) != m["tokenizer"]["sha256"]:
        raise ValueError("Wrong tokenizer.json")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as tmp:
        seen = sqlite3.connect(Path(tmp) / "seen.sqlite")
        try:
            seen.execute("CREATE TABLE docs (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            seen.execute("PRAGMA cache_size=-524288")
            val = encode(raw, m, tokenizer, seen, "validation")
            pack(output, m["splits"]["monitor"], val)
            pack(output, m["splits"]["final"], val)
            val.close()
            pack(output, m["splits"]["train"], encode(raw, m, tokenizer, seen, "train"))
        finally:
            seen.close()
    # Only publish a manifest after the seven binary hashes match the experiment.
    (output / "manifest.json").write_bytes(MANIFEST.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared pool, or a new output directory with --raw",
    )
    options = p.add_mutually_exclusive_group()
    options.add_argument(
        "--raw", type=Path, help="Root containing tokenizer.json and data/*.parquet"
    )
    options.add_argument(
        "--archive",
        action="store_true",
        help="Also verify the original SQLite and JSONL audit files",
    )
    a = p.parse_args()
    if a.raw:
        rebuild(a.raw, a.data)
    verify(a.data, a.archive)
