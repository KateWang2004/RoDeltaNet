"""Ascend operators and portable CPU references for the 340M backbone.

FP32 NPU paths use native kernels with autograd and no host tensor transfers.
BF16 short convolution uses native NPU conv1d with explicitly BF16 operands;
its CPU reference accumulates in FP32 and rounds the output to BF16.
Unsupported native calls raise; there is no exception-driven device fallback.
"""

import torch
from torch.nn import functional as F


def rms_norm(x, weight, epsilon):
    if x.device.type == "npu" and x.dtype == torch.float32:
        import torch_npu

        if weight.dtype != torch.float32 or weight.device != x.device:
            raise TypeError("NPU FP32 RMSNorm requires FP32 weight on the same NPU")
        return torch_npu.npu_rms_norm(x, weight, epsilon=epsilon)[0]
    return (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon) * weight
    ).to(x.dtype)


def short_conv(joined, weight):
    """Width-four depthwise cross-correlation, including arbitrary cache prefix."""
    if joined.device.type == "npu":
        if joined.dtype not in (torch.float32, torch.bfloat16) or weight.device != joined.device:
            raise TypeError("NPU depthwise convolution requires FP32/BF16 colocated tensors")
        with torch.autocast(joined.device.type, enabled=False):
            return F.conv1d(joined, weight.to(joined.dtype), groups=joined.shape[1])
    if joined.dtype == torch.bfloat16:
        # Independent CPU reference: BF16 operands, FP32 accumulation, BF16 output.
        with torch.autocast("cpu", enabled=False):
            return F.conv1d(
                joined.float(), weight.to(joined.dtype).float(), groups=joined.shape[1]
            ).to(joined.dtype)
    length = joined.shape[-1] - weight.shape[-1] + 1
    return sum(
        joined[..., i : i + length] * weight[:, 0, i][None, :, None]
        for i in range(weight.shape[-1])
    )


def operator_policy():
    return dict(
        rms_norm="torch_npu.npu_rms_norm (FP32 NPU)",
        short_conv="aten.conv1d depthwise (FP32 or explicitly BF16 NPU)",
        linear="aten.linear -> NPU mm",
        matmul="aten.mm/bmm -> NPU kernels",
        swiglu="aten.silu * up; fused concatenation is slower",
        triangular="stable recursive block inverse, implicit first-order backward; optional NPU graph replay",
        loss="FP32 max-shift + npu_cross_entropy_loss default mean; portable token NLL metrics",
        bf16="dense AMP and native BF16 conv; FP32 recurrence; official writeback parity incomplete",
    )
