"""Read-only FP32 fixed-input probes; actual token states from solved recurrence.

R strength uses all nonzero-reference token/head observations. Old-state metrics
use the declared chunks/positions, equally weighted, with undefined ratios counted.
Never call inside training autograd; preserve model mode and all RNG streams.
"""

import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from .device import rng_state, restore_rng, sync
from .helpers import atomic_json

FLOOR = 1e-12
R_NAMES = [
    "r_strength",
    "reference_norm",
    "value_norm",
    "denominator",
    "clip_saturated",
    "denominator_floor",
    "raw_B_opnorm",
    "operand_B_opnorm",
    "alpha",
    "r_coefficient",
    "raw_positive_shift",
    "raw_negative_shift",
    "zero_reference",
]


def norm(x, axes=-1):
    return np.sqrt(np.sum(x * x, axis=axes))


def ratio(a, b):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=np.asarray(b) > FLOOR,
    )


def summary(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    v = a[np.isfinite(a)]
    out = dict(count=int(a.size), finite_count=int(v.size), undefined_count=int(a.size - v.size))
    out.update(
        {
            k: float(f(v)) if v.size else None
            for k, f in dict(
                mean=np.mean,
                p50=lambda x: np.quantile(x, 0.5),
                p95=lambda x: np.quantile(x, 0.95),
                p99=lambda x: np.quantile(x, 0.99),
                max=np.max,
            ).items()
        }
    )
    return out


def as_double(x):
    return x.detach().cpu().double().numpy()


def state_at(state, u, ee, lg, position):
    """State BEFORE position, including all earlier actual writes in this chunk."""
    prefix = np.cumsum(lg, axis=-1)
    before = np.zeros_like(prefix[..., 0]) if position == 0 else prefix[..., position - 1]
    out = np.exp(before)[..., None, None] * state
    if position:
        out = out + np.einsum(
            "...j,...jka,...jav->...kv",
            np.exp(before[..., None] - prefix[..., :position]),
            u[..., :position, :, :],
            ee[..., :position, :, :],
            optimize=True,
        )
    return out


def probe(model, inputs, window_indices, settings, device, check_transparency=False):
    from .rank3_observer import Observer

    saved = rng_state(device)
    mode = model.training
    started = time.monotonic()
    try:
        model.eval()
        ids = torch.tensor(np.asarray(inputs[0], dtype=np.int64)[None, :], device=device)
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            reference = (
                model(ids, last_only=True)[0].detach().clone() if check_transparency else None
            )
            model.diagnostic_rule = settings.get("rule", "raw")
            model.diagnostic_parameter = settings.get("parameter", 0.75)
            observer = Observer(model, settings["old_chunks"], settings["old_positions"])
            with observer:
                for index, window in zip(window_indices, inputs):
                    observer.start_window(int(index))
                    x = torch.tensor(np.asarray(window, dtype=np.int64)[None, :], device=device)
                    logits = model(x, last_only=True)[0]
                    if not bool(torch.isfinite(logits).all().item()):
                        raise FloatingPointError("Nonfinite probe logits")
                    if reference is not None:
                        if not torch.equal(reference, logits):
                            raise ValueError("Observer changed forward output")
                        reference = None
                    observer.flush()
        sync(device)
        result, samples = observer.results()
        result.update(
            window_indices=list(map(int, window_indices)),
            input_sha256=hashlib.sha256(np.asarray(inputs, dtype="<i8").tobytes()).hexdigest(),
            precision="fp32",
            old_chunks=settings["old_chunks"],
            old_positions=settings["old_positions"],
            ratio_denominator_floor=FLOOR,
            transparency_checked=check_transparency,
            optimizer_updates=0,
            seconds=time.monotonic() - started,
        )
        return result, samples
    finally:
        model.train(mode)
        restore_rng(saved, device)


def persist(run, step, result, samples, save_samples=True):
    folder = Path(run) / "r_monitor"
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(result, step=int(step))
    target = folder / ("step_%08d.json" % step)
    if target.exists():
        # A failed update can leave diagnostics newer than latest.json.
        target.rename(folder / f"interrupted_{step:08d}_{time.time_ns()}.json")
    atomic_json(target, result)
    if save_samples and samples:
        target_npz = folder / ("step_%08d_old_samples.npz" % step)
        np.savez_compressed(target_npz, **samples)
    return result
