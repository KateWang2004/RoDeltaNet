"""Compare AMP with an FP32 reference before committing to a long run."""

import torch
import torch.distributed as dist
from .helpers import atomic_json, gather_objects, any_rank
from .losses import cross_entropy
from .device import sync


def precision_check(model, ids, device, run, identity):
    from .precision_metrics import (
        tensor_metrics,
        gradient_metrics,
        gates_passed,
        precision_dtype_probes,
        GATES,
    )

    model.train()
    model.zero_grad(set_to_none=True)
    logits, _ = model(ids)
    loss = cross_entropy(logits[:, :-1].contiguous(), ids[:, 1:])
    loss.backward()
    reference_logits = logits.detach().cpu()
    reference_loss = float(loss.detach().cpu())
    reference_grad = {
        n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
    }
    del logits, loss
    model.zero_grad(set_to_none=True)
    handles, observed, expected = precision_dtype_probes(model, "bf16_fp32_prefix4")
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits, _ = model(ids)
            loss = cross_entropy(logits[:, :-1].contiguous(), ids[:, 1:])
        loss.backward()
        sync(device)
        metrics = dict(
            logits=tensor_metrics(logits, reference_logits),
            gradients=gradient_metrics(model, reference_grad),
            loss_abs=abs(float(loss.detach().cpu()) - reference_loss),
        )
        passed = gates_passed(metrics) and observed == expected
        result = dict(
            status="passed" if passed else "failed",
            rank=dist.get_rank(),
            metrics=metrics,
            gates=GATES,
            dtype_probes_match=observed == expected,
            observed=observed,
            expected=expected,
            optimizer_updates=0,
            precision_batch_size=int(ids.shape[0]),
            context_length=int(ids.shape[1]),
        )
    finally:
        for h in handles:
            h.remove()
    rows = gather_objects(result, device)
    if dist.get_rank() == 0:
        atomic_json(
            run / "precision.json",
            dict(
                status="passed" if all(x["status"] == "passed" for x in rows) else "failed",
                identity=identity,
                ranks=rows,
            ),
        )
    if any_rank(not passed, device):
        raise ValueError("Full model precision gate failed; see precision.json")
