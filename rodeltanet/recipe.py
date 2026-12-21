"""Resolve the two archived 340M recipes and a separate CPU smoke test."""

from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .checkpoints import source_digest
from .data_access import sha256_file, TokenDataset, validate_manifest
from .helpers import assert_rank_identity

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
VARIANTS = {
    "rodeltanet-key": "478c32ae17ba144499b54def953725bd90a96aef3d00f6feff363e36d3eaa901",
    "rodeltanet": "1be97ad6155778c3196b60ab498123e9345c3b51e742898aacd6ed84614ef58f",
}
ARCH_SHA = "0a0a26ecf4d8418f8c55b80bdf20a4036a4aae63884b5a1a53618146da2ab087"
INIT_SHA = "ba356a943ead960c0029d638652e58cdc5ed96584285df686cf72fe1df3c3b1b"
ORDER_SHA = "9c592c1fd407c0e028b9bebd3d7d8fba709b35191a21d2de0234d19e9e04de08"


def read_config(filename, expected):
    raw = (CONFIGS / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Expected unmodified {filename} with LF endings")
    return json.loads(raw)


def recipe(variant, smoke=False):
    spec = read_config(variant + ".json", VARIANTS[variant])
    arch = read_config("architecture_340m.json", ARCH_SHA)
    if smoke:
        # Keep 3 chunks and cross the FP32-prefix boundary in the small model.
        arch.update(
            hidden_size=32,
            num_heads=2,
            head_dim=16,
            intermediate_size=64,
            num_hidden_layers=5,
            vocab_size=128,
        )
        spec.update(
            job_name=variant + "-smoke",
            nodes=1,
            world_size=1,
            cards_per_node=1,
            microbatch=2,
            total_steps=2,
            stage_stop_at=2,
            precision="fp32",
            summary_rank=16 if variant == "rodeltanet-key" else None,
            expected_data_manifest_sha256=None,
            early_sampling=None,
            save_every=1,
        )
    return spec, arch


class SyntheticWindows:
    num_windows = 4

    def __init__(self):
        self.ids = np.random.default_rng(10).integers(
            0, 128, (self.num_windows, 192), dtype=np.uint16
        )

    def get_window(self, index):
        return self.ids[index], 191


def load_data(args, spec, arch, device, local_rank):
    if args.smoke:
        data = SyntheticWindows()
        manifest = dict(seq_len=192)
    else:
        if sha256_file(args.data / "manifest.json") != spec["expected_data_manifest_sha256"]:
            raise ValueError(
                "Expected the original SlimPajama 16B pool (see configs/data_manifest.json)"
            )
        # Each host hashes its own copy once, before the first optimizer update.
        manifest = validate_manifest(args.data, verify_hashes=(local_rank == 0), runtime_only=True)
        data = TokenDataset(args.data)
    order = np.random.default_rng(spec["seed"]).permutation(data.num_windows)
    order_sha = hashlib.sha256(np.asarray(order, dtype="<i8").tobytes()).hexdigest()
    if not args.smoke and order_sha != ORDER_SHA:
        raise ValueError("Window order differs from seed 42")
    identity = dict(
        variant=args.variant,
        spec=spec,
        architecture=arch,
        data_manifest_sha256=spec["expected_data_manifest_sha256"],
        source_sha256=source_digest(),
        device_type=device.type,
        torch=str(torch.__version__),
        numpy=np.__version__,
        torch_npu=None if args.smoke else version("torch-npu"),
        triangular_backend=os.environ["KVCACHE_TRIANGULAR_BACKEND"],
        sequence_length=manifest["seq_len"],
        smoke=args.smoke,
    )
    assert_rank_identity(identity, device, "training identity")
    return manifest, data, order, order_sha, identity


def ranks(spec, smoke):
    if smoke:
        return 0, 1, 0
    rank, world, local, local_world, node = (
        int(os.environ[k])
        for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK")
    )
    if not (
        world == spec["world_size"]
        and local_world == spec["cards_per_node"]
        and 0 <= local < local_world
        and 0 <= node < spec["nodes"]
        and rank == node * local_world + local
    ):
        raise ValueError("Use torchrun with two nodes and eight NPU workers per node")
    return rank, world, local


def due(spec, step, interval):
    early = spec.get("early_sampling")
    if early and step <= early["through"]:
        interval = early["every"]
    return step % interval == 0
