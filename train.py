"""One worker per Ascend NPU, or a small single-process test on CPU."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from rodeltanet import checkpoints, stability_probe
from rodeltanet.data_access import TokenDataset
from rodeltanet.device import setup, sync, restore_rng, precision_state
from rodeltanet.helpers import (
    StopController,
    any_rank,
    barrier,
    append_json,
    assert_rank_identity,
    atomic_json,
    evaluate,
    gather_objects,
    lr_multiplier,
    model_digest,
)
from rodeltanet.losses import cross_entropy
from rodeltanet.model import build_model, runtime_configuration, set_precision_policy
from rodeltanet.recipe import INIT_SHA, VARIANTS, recipe, load_data, ranks, due


def update(ddp, optimizer, step, ids, spec, device):
    """One original global update, including gradient checks before AdamW."""
    model = ddp.module if isinstance(ddp, DDP) else ddp
    stability_probe.begin(step + 1)
    lr = spec["optimizer"]["lr"] * lr_multiplier(
        step,
        total=spec["schedule_steps"],
        warmup=spec["warmup_steps"],
        minimum=spec["min_lr_ratio"],
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    losses = torch.zeros((), device=device)
    sync(device)
    if device.type == "npu":
        torch.npu.reset_peak_memory_stats(device)
    tick = time.monotonic()
    count = spec["gradient_accumulation"]
    size = spec["microbatch"]
    for micro in range(count):
        with ddp.no_sync() if isinstance(ddp, DDP) and micro + 1 < count else nullcontext():
            x = ids[micro * size : (micro + 1) * size]
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=spec["precision"] == "bf16"
            ):
                logits, _ = ddp(x)
                loss = cross_entropy(logits[:, :-1].contiguous(), x[:, 1:])
            (loss / count).backward()
            losses += loss.detach() / count
            del loss, logits
    stability = stability_probe.report()
    if any_rank(stability["nonfinite"], device):
        raise FloatingPointError("Nonfinite recurrent state or output before update")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), spec["optimizer"]["clip_norm"], foreach=False
    )
    bad = any(
        p.grad is None or p.grad.dtype != torch.float32
        for p in model.parameters()
        if p.requires_grad
    )
    bad = bad or not bool(torch.isfinite(losses).cpu()) or not bool(torch.isfinite(norm).cpu())
    if any_rank(bad, device):
        raise FloatingPointError("Nonfinite loss or gradient, or missing FP32 gradient")
    optimizer.step()
    sync(device)
    if dist.is_initialized():
        dist.all_reduce(losses)
    performance = dict(update_seconds=time.monotonic() - tick)
    if device.type == "npu":
        performance.update(
            peak_allocated_gib=torch.npu.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.npu.max_memory_reserved(device) / 2**30,
        )
    return dict(
        loss=float((losses / spec["world_size"]).cpu()),
        lr=lr,
        grad_norm=float(norm.cpu()),
        performance_by_rank=gather_objects(performance, device),
        stability_by_rank=gather_objects(stability, device),
    )


def observe(model, args, spec, step, device):
    """The two historical jobs measured different correction statistics."""
    settings = dict(
        spec["r_monitor"], rule=spec["r_rule"], parameter=spec["eta"], clip_upper=spec["clip_upper"]
    )
    indices = settings["window_indices"]
    dataset = TokenDataset(args.data, "monitor")
    if args.variant == "rodeltanet-key":
        from rodeltanet.key import direction_probe

        relative = direction_probe(model, dataset, indices, device)
        if not math.isfinite(relative):
            raise FloatingPointError("Nonfinite write-key correction")
        atomic_json(
            args.run_dir / f"direction_{step:08d}.json",
            dict(
                step=step,
                mean_relative_write_key=relative,
                rule=spec["update_rule"],
                indices=indices,
            ),
        )
    else:
        from rodeltanet.r_monitor import probe, persist

        inputs = np.stack([dataset.get_window(i)[0] for i in indices])
        stats, samples = probe(
            model, inputs, indices, settings, device, check_transparency=(step == 0)
        )
        persist(args.run_dir, step, stats, samples, settings["save_old_samples"])


def run(args, spec, arch, rank, world, local, device):
    folder = args.run_dir
    target = args.stop_at if args.stop_at is not None else spec["total_steps"]
    if not 1 <= target <= spec["total_steps"]:
        raise ValueError(f"Stop step must be in [1, {spec['total_steps']}]")
    if rank == 0:
        if args.resume:
            if not (folder / "latest.json").is_file():
                raise FileNotFoundError(f"No committed checkpoint in {folder}")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.iterdir()):
                raise FileExistsError("Use a fresh output directory or --resume")
    barrier()
    manifest, data, order, order_sha, identity = load_data(args, spec, arch, device, local)
    batch = world * spec["microbatch"] * spec["gradient_accumulation"]
    if spec["total_steps"] * batch > data.num_windows:
        raise ValueError("Not enough distinct training windows")
    model = build_model(dict(arch, eta=spec["eta"]), args.variant, spec["seed"]).to(device)
    model.checkpointing = True
    set_precision_policy(model, spec["precision_policy"])
    runtime = assert_rank_identity(runtime_configuration(model), device, "effective model")
    initial_sha = assert_rank_identity(model_digest(model), device, "initial model")
    if not args.smoke and initial_sha != INIT_SHA:
        raise ValueError(
            f"Initial weights differ from the archived seed-42 run ({initial_sha}). Check the training environment."
        )
    if args.precision_check:
        from rodeltanet.qualification import precision_check

        x = data.get_window(int(order[rank]))[0].astype("int64")
        precision_check(model, torch.tensor(x[None], device=device), device, folder, identity)
        return
    opt = spec["optimizer"]
    # Original recipe applies weight decay uniformly to all trainable parameters.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=opt["lr"],
        betas=tuple(opt["betas"]),
        eps=opt["eps"],
        weight_decay=opt["weight_decay"],
        foreach=False,
    )
    step = cursor = 0
    controller = StopController()
    pending_rng = None
    if args.resume:
        step, cursor, controller, pending_rng = checkpoints.resume(
            folder, model, optimizer, identity, runtime, order_sha, device, batch
        )
        if target <= step:
            raise ValueError("The target step must exceed the latest saved step")
    ddp = (
        model
        if args.smoke
        else DDP(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    )
    assert_rank_identity(model_digest(model), device, "initial/restored model")
    if pending_rng is not None:
        restore_rng(pending_rng, device)
    if rank == 0 and not args.resume:
        atomic_json(
            folder / "run_metadata.json",
            dict(
                identity=identity,
                runtime=runtime,
                precision=precision_state(device),
                global_batch=batch,
                context_length=manifest["seq_len"],
                initial_model_sha256=initial_sha,
                order_sha256=order_sha,
            ),
        )

    def validate(split):
        result = evaluate(
            model,
            TokenDataset(args.data, split),
            manifest,
            device,
            rank,
            world,
            manifest["splits"][split]["effective_targets"],
        )
        if split == "monitor":
            controller.observe_validation(step, result["nll"])
        if rank == 0:
            name = f"eval_monitor_{step:08d}.json" if split == "monitor" else "eval_final.json"
            atomic_json(folder / name, dict(result, step=step, eta=spec["eta"]))
            print(
                json.dumps(dict(step=step, split=split, nll=result["nll"], ppl=result["ppl"])),
                flush=True,
            )

    def save():
        checkpoints.save(
            model, optimizer, controller, step, cursor, identity, runtime, order_sha, device, folder
        )

    if not args.smoke and not args.resume:
        if rank == 0:
            observe(model, args, spec, 0, device)
        validate("monitor")
        save()
    last_saved = step
    model.train()
    seq_len = manifest["seq_len"]
    log = folder / "training.jsonl"
    if rank == 0 and args.resume and log.exists():
        # Preserve the interrupted tail separately if a crash happened between saves.
        lines = log.read_text().splitlines()
        valid = []
        for index, line in enumerate(lines):
            try:
                if json.loads(line)["step"] <= step:
                    valid.append(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                # A preemption may have interrupted the final append.
        if len(valid) != len(lines):
            log.rename(folder / f"interrupted_{time.time_ns()}.jsonl")
            log.write_text("".join(line + "\n" for line in valid))
    while step < target:
        if any_rank((folder / "STOP").exists(), device):
            break
        indices = order[cursor : cursor + batch][rank::world]
        if len(indices) != spec["microbatch"] * spec["gradient_accumulation"]:
            raise ValueError("Incomplete global batch")
        ids = torch.tensor(
            np.stack([data.get_window(int(i))[0] for i in indices]).astype("int64"), device=device
        )
        metrics = update(ddp, optimizer, step, ids, spec, device)
        step += 1
        cursor += batch
        anomaly = controller.observe_loss(metrics["loss"])
        batch_sha = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
        row = dict(
            step=step,
            **metrics,
            eta=spec["eta"],
            seed=spec["seed"],
            r_rule=spec["r_rule"],
            anomaly=anomaly,
            window_cursor=cursor,
            input_tokens=cursor * seq_len,
            effective_targets=cursor * (seq_len - 1),
            input_window_sha256_by_rank=gather_objects(batch_sha, device),
        )
        if rank == 0:
            append_json(log, row)
            print(
                json.dumps(
                    {k: row[k] for k in ("step", "loss", "lr", "grad_norm", "input_tokens")}
                ),
                flush=True,
            )
        if not args.smoke:
            if due(spec, step, spec["eval_every"]) or step == target:
                validate("monitor")
            monitor = spec["r_monitor"]
            if rank == 0 and (
                due(spec, step, monitor["every"])
                or step in monitor["extra_steps"]
                or step == target
            ):
                observe(model, args, spec, step, device)
        if due(spec, step, spec["save_every"]) or step == target:
            save()
            last_saved = step
    if last_saved != step:
        save()
    if not args.smoke and step == spec["total_steps"]:
        validate("final")
    if rank == 0:
        atomic_json(
            folder / "status.json",
            dict(
                step=step,
                window_cursor=cursor,
                stage_stop_at=target,
                status="completed" if step == target else "paused",
                full_budget_completed=step == spec["total_steps"],
            ),
        )
    barrier()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Empty shared directory, or the previous directory with --resume",
    )
    p.add_argument("--data", type=Path, help="Root of the prepared SlimPajama pool")
    p.add_argument(
        "--stop-at", type=int, help="Absolute optimizer step, without changing the LR schedule"
    )
    p.add_argument("--resume", action="store_true", help="Resume latest.json from this trusted run")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Small CPU model, synthetic windows, at most two updates",
    )
    p.add_argument(
        "--precision-check",
        action="store_true",
        help="Compare FP32 and BF16 on the NPU without an update",
    )
    args = p.parse_args(argv)
    if not args.smoke and args.data is None:
        p.error("--data is required for NPU training")
    if args.smoke and (args.data or int(os.environ.get("WORLD_SIZE", 1)) != 1):
        p.error("--smoke uses synthetic data in one process")
    if args.precision_check and (args.smoke or args.resume or args.stop_at is not None):
        p.error("--precision-check requires a separate, fresh NPU run")
    spec, arch = recipe(args.variant, args.smoke)
    rank, world, local = ranks(spec, args.smoke)
    os.environ["KVCACHE_TRIANGULAR_BACKEND"] = "native" if args.smoke else "graphed"
    if args.smoke:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
    device = setup("cpu" if args.smoke else f"npu:{local}", spec["seed"])
    if not args.smoke:
        dist.init_process_group("hccl", timeout=timedelta(seconds=3600))
    try:
        run(args, spec, arch, rank, world, local, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
