"""Local/shared-filesystem checkpoints. Publish latest.json only after all writes."""

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from .data_access import sha256_file
from .device import restore_rng, rng_state
from .helpers import (
    atomic_checkpoint,
    atomic_json,
    any_rank,
    barrier,
    assert_rank_identity,
    cpu_tree,
    finite_tensors,
    gather_objects,
    model_digest,
    StopController,
)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_digest():
    folder = Path(__file__).resolve().parent
    files = [folder.parent / "train.py", *folder.glob("*.py")]
    return canonical({p.name: sha256_file(p) for p in files})


def save(model, optimizer, controller, step, cursor, identity, runtime, order_sha, device, run):
    tensors = list(model.parameters()) + [v for s in optimizer.state.values() for v in s.values()]
    if any_rank(not finite_tensors(tensors), device):
        raise FloatingPointError("Nonfinite model or Adam before checkpoint")
    digest = assert_rank_identity(model_digest(model), device, "checkpoint model")
    saved_rng = rng_state(device)
    rngs = gather_objects(saved_rng, device)
    if not dist.is_initialized() or dist.get_rank() == 0:
        name = f"step_{step:08d}.pt"
        target = run / name
        if target.exists():
            raise FileExistsError(target)
        state = dict(
            schema_version=1,
            model=cpu_tree(model.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()),
            step=step,
            window_cursor=cursor,
            rng_by_rank=rngs,
            controller=controller.state_dict(),
            identity=identity,
            runtime=runtime,
            order_sha256=order_sha,
            model_sha256=digest,
            last_lr=optimizer.param_groups[0]["lr"],
        )
        atomic_checkpoint(target, state)
        commit = dict(
            file=name,
            sha256=sha256_file(target),
            step=step,
            window_cursor=cursor,
            identity_sha256=canonical(identity),
        )
        atomic_json(run / (name + ".json"), commit)
        if controller.best_step == step:
            atomic_json(run / "best_monitor.json", dict(**commit, monitor_nll=controller.best_nll))
        atomic_json(run / "latest.json", commit)
    barrier()
    restore_rng(saved_rng, device)


def resume(run, model, optimizer, identity, runtime, order_sha, device, batch):
    """Load a trusted run only. RNG states include Python and NumPy objects."""
    commit = json.loads((run / "latest.json").read_bytes())
    assert_rank_identity(commit, device, "latest checkpoint")
    path = run / f"step_{int(commit['step']):08d}.pt"
    if (
        commit["file"] != path.name
        or commit["identity_sha256"] != canonical(identity)
        or json.loads((run / (path.name + ".json")).read_bytes()) != commit
    ):
        raise ValueError("Run identity or checkpoint metadata mismatch")
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0 and sha256_file(path) != commit["sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch")
    barrier()
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (
        saved["identity"] != identity
        or saved["runtime"] != runtime
        or saved["order_sha256"] != order_sha
        or len(saved["rng_by_rank"]) != identity["spec"]["world_size"]
    ):
        raise ValueError("Code, data, order, runtime, or topology differs from checkpoint")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    for state in optimizer.state.values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in state and state[k].dtype != torch.float32:
                raise ValueError("Adam moments must remain FP32")
    step, cursor = saved["step"], saved["window_cursor"]
    if (
        model_digest(model) != saved["model_sha256"]
        or cursor != step * batch
        or commit["step"] != step
        or commit["window_cursor"] != cursor
    ):
        raise ValueError("Checkpoint model or data cursor invalid")
    return step, cursor, StopController(saved["controller"]), saved["rng_by_rank"][rank]
