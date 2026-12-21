"""FP32 CE: shifted NPU fusion for training, portable token NLLs for metrics."""

import torch


def pairwise_sum(values):
    """Balanced FP32 reduction; keeps all training arithmetic on its device."""
    v = values.reshape(-1)
    if not v.numel():
        raise ValueError("nonempty loss required")
    while v.numel() > 1:
        n = v.numel()
        pairs = v[: n // 2 * 2].reshape(-1, 2)
        # Explicit addition, rather than a backend reduction with unknown order.
        folded = pairs[:, 0] + pairs[:, 1]
        v = torch.cat((folded, v[-1:])) if n % 2 else folded
    return v[0]


def cross_entropy(logits, targets, reduction="mean"):
    return _cross_entropy(logits, targets, reduction, use_npu=True)


def cross_entropy_reference(logits, targets, reduction="mean"):
    """v2 portable arithmetic for independent operator comparisons."""
    return _cross_entropy(logits, targets, reduction, use_npu=False)


def _cross_entropy(logits, targets, reduction, use_npu):
    """Dense, unweighted, unsmoothed CE; padding/ignore_index are unsupported.

    Subtract the maximum before logsumexp and before target subtraction to
    avoid cancellation near a confident prediction. Detaching the maximum
    leaves the exact CE derivative unchanged. FP32 is explicit under AMP.
    """
    if targets.shape != logits.shape[:-1]:
        raise ValueError("target shape must match logits without vocabulary")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError(reduction)
    with torch.autocast(logits.device.type, enabled=False):
        z = logits.float()
        z = z - z.detach().amax(-1, keepdim=True)
        if use_npu and z.device.type == "npu" and reduction == "mean":
            import torch_npu

            # Use the default mean signature: installed autograd supports it.
            # Shifting removes target/logsumexp cancellation and improves the
            # fused gradient at large logits. No model tensor leaves the NPU.
            return torch_npu.npu_cross_entropy_loss(
                z.reshape(-1, z.shape[-1]), targets.reshape(-1)
            )[0].reshape(())
        values = torch.logsumexp(z, -1) - z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if reduction == "none":
            return values
        result = pairwise_sum(values)
        return result / values.numel() if reduction == "mean" else result


def metric_sum_fp64(values):
    """Explicit metric accumulation on CPU FP64, after device FP32 token NLLs.

    This is a small per-token metrics transfer, not a hidden recurrence or
    model-operator fallback. Training backward does not use this function.
    """
    return float(values.detach().cpu().double().sum())
