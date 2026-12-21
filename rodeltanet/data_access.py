"""Read-only access to the sealed, nonrepeating pretraining token pool (no torch import)."""

import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_CORPUS = ("gmongaras/SlimPajama-627B_Reupload", "c34c22dbb10ae6b264a2f357a909d1a537141b36")
EXPECTED_TOKENIZER = ("fla-hub/transformer-1.3B-100B", "d6f66f4181fa669e5863327815b44533e3a395e7")
EXPECTED_TOKENIZER_FILES = {
    "tokenizer.json": "fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc",
    "tokenizer_config.json": "747ec99bae3fd9d7bf9c3b9172e5ca0d82ca0d23d64a58ef1752b612f196817b",
    "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(data_dir, verify_hashes=True, *, runtime_only=False):
    """Check all token and evaluation files. Archive mode also checks the audit database and document logs."""
    root = Path(data_dir)
    if root.is_file():
        root = root.parent
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "ready" or manifest.get("schema_version") != 1:
        raise ValueError("Data manifest is not a completed schema-v1 preparation")
    if manifest["vocab_size"] != 32000 or manifest["seq_len"] != 2048:
        raise ValueError("Unexpected vocabulary or context length")
    corpus, tokenizer = manifest["corpus"], manifest["tokenizer"]
    if (corpus["repo"], corpus["revision"]) != EXPECTED_CORPUS:
        raise ValueError("Manifest is not the fixed author corpus revision")
    if (tokenizer["repo"], tokenizer["revision"]) != EXPECTED_TOKENIZER:
        raise ValueError("Manifest is not the fixed author tokenizer revision")
    if (
        tokenizer.get("files") != EXPECTED_TOKENIZER_FILES
        or tokenizer["sha256"] != EXPECTED_TOKENIZER_FILES["tokenizer.json"]
    ):
        raise ValueError("Manifest tokenizer file hashes are not the pinned author tokenizer")
    if tokenizer.get("add_bos_token") is not True or tokenizer.get("add_eos_token") is not False:
        raise ValueError("Unexpected BOS/EOS preprocessing")
    packing = manifest["packing"]
    if (
        packing.get("nonoverlapping_windows") is not True
        or packing.get("cross_document_context") is not True
        or packing.get("window_state_reset") is not True
        or packing.get("automatic_repetition") is not False
    ):
        raise ValueError("Unexpected packing or repetition policy")
    dedup = manifest["deduplication"]
    if (
        dedup.get("key") != "SHA256 UTF-8 exact full document text"
        or dedup.get("within_and_across_splits") is not True
    ):
        raise ValueError("Missing exact document deduplication before packing")
    if set(manifest["splits"]) != {"train", "monitor", "final"}:
        raise ValueError("Expected three distinct train/monitor/final splits")
    if manifest.get("dtype") != "uint16":
        raise ValueError("Unexpected root binary format")

    def checked_file(name):
        path = Path(name)
        if path.name != name or path.is_absolute():
            raise ValueError("Manifest data files must be direct children of the pool")
        return root / name

    for split in ("train", "monitor", "final"):
        info = manifest["splits"][split]
        for key in (
            "tokens",
            "raw_tokens",
            "num_windows",
            "effective_targets",
            "last_window_valid_targets",
            "documents",
        ):
            if type(info[key]) is not int or info[key] <= 0:
                raise ValueError("Invalid nonpositive or noninteger split count: " + key)
        if info["dtype"] != "uint16" or info["num_windows"] <= 0:
            raise ValueError("Unexpected binary format or empty split")
        if (
            info["effective_targets"]
            != (info["num_windows"] - 1) * 2047 + info["last_window_valid_targets"]
        ):
            raise ValueError("Target count does not agree with the window mask")
        if not 1 <= info["last_window_valid_targets"] <= 2047:
            raise ValueError("Invalid final window target mask")
        if split == "train":
            if (
                info["num_windows"] != info["tokens"] // 2048
                or info["raw_tokens"] != info["tokens"]
                or info["last_window_valid_targets"] != 2047
                or info["unused_tail_tokens"] != info["tokens"] % 2048
            ):
                raise ValueError("Training windows/tail do not match the stored nonpadded pool")
        else:
            full, rem = divmod(info["effective_targets"], 2047)
            expected_raw = full * 2048 + (rem + 1 if rem else 0)
            if (
                info["tokens"] != info["num_windows"] * 2048
                or info["raw_tokens"] != expected_raw
                or info["padding_tokens"] != info["tokens"] - info["raw_tokens"]
            ):
                raise ValueError("Held-out windows, target mask or padding do not match")
            for key, itemsize in (("sources_file", 1), ("document_ids_file", 4)):
                if checked_file(info[key]["file"]).stat().st_size != info["tokens"] * itemsize:
                    raise ValueError("Held-out sidecar size mismatch: " + key)
        if (
            sum(info["source_tokens"].values()) != info["raw_tokens"]
            or sum(info["source_documents"].values()) != info["documents"]
        ):
            raise ValueError("Source counts do not sum to the prepared split totals")
        if dedup["documents"][split] != info["documents"]:
            raise ValueError("Dedup document count disagrees with the split")
        binary = checked_file(info["file"])
        if binary.stat().st_size != info["tokens"] * 2:
            raise ValueError("Token binary size mismatch: " + split)
        for spec in [info] + [
            info[key]
            for key in ("documents_file", "sources_file", "document_ids_file")
            if key in info and not (runtime_only and key == "documents_file")
        ]:
            path = checked_file(spec["file"])
            if verify_hashes and sha256_file(path) != spec["sha256"]:
                raise ValueError("Data hash mismatch: " + str(path))
    if (
        verify_hashes
        and not runtime_only
        and sha256_file(root / "document_hashes.sqlite") != dedup["database_sha256"]
    ):
        raise ValueError("Deduplication database hash mismatch")
    return manifest


class TokenDataset:
    """Windows are indexed once; this class never wraps or shuffles indices."""

    def __init__(self, data_dir, split="train"):
        self.root = Path(data_dir)
        if self.root.is_file():
            self.root = self.root.parent
        self.manifest = validate_manifest(self.root, verify_hashes=False)
        self.info = self.manifest["splits"][split]
        self.split = split
        self.num_windows = self.info["num_windows"]
        self.effective_targets = self.info["effective_targets"]
        self.identity = {
            "manifest_sha256": sha256_file(self.root / "manifest.json"),
            "split": split,
            "sha256": self.info["sha256"],
            "tokenizer_sha256": self.manifest["tokenizer"]["sha256"],
        }
        self.tokens = np.memmap(self.root / self.info["file"], mode="r", dtype="<u2")
        self._sources = self._sidecar("sources_file", "u1")
        self._documents = self._sidecar("document_ids_file", "<u4")

    def _sidecar(self, key, dtype):
        if key not in self.info:
            return None
        data = np.memmap(self.root / self.info[key]["file"], mode="r", dtype=dtype)
        if len(data) != len(self.tokens):
            raise ValueError("Sidecar length mismatch")
        return data

    def _bounds(self, index):
        if not 0 <= index < self.num_windows:
            raise IndexError("Token pool exhausted: automatic repetition is prohibited")
        return index * 2048, (index + 1) * 2048

    def get_window(self, index):
        start, end = self._bounds(index)
        valid = self.info["last_window_valid_targets"] if index == self.num_windows - 1 else 2047
        return np.array(self.tokens[start:end], copy=True), valid

    def get_target_sources(self, index):
        if self._sources is None:
            raise ValueError(
                "Per-token sources are available for monitor/final only; train has document spans"
            )
        start, end = self._bounds(index)
        return np.array(self._sources[start + 1 : end], copy=True)

    def get_target_documents(self, index):
        if self._documents is None:
            raise ValueError("Per-token document IDs are available for monitor/final only")
        start, end = self._bounds(index)
        return np.array(self._documents[start + 1 : end], copy=True)
