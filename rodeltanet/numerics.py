"""FP32 unit triangular solves using stable block inversion on NPU AI cores.

The baseline native solve is retained for CPU references and explicit A/B tests.
This is block forward substitution, never a large finite Neumann polynomial.
The custom backward implements the exact first-order implicit solve derivative.
"""

import os
import torch
from torch.autograd.function import once_differentiable


def recursive_inverse(a):
    """Invert diagonal blocks in parallel, doubling from exact 1x1 blocks.

    For A=[[L,0],[C,R]], the lower block is -R^-1 C L^-1. All products
    stay in the input dtype. Non-power-of-two sizes are padded with identity.
    Upper triangle and input diagonal are ignored (unit-diagonal contract).
    """
    n = a.shape[-1]
    p = 1 << (n - 1).bit_length()
    if p != n:
        a = torch.nn.functional.pad(a, (0, p - n, 0, p - n))
    lead = a.shape[:-2]
    inverse = a.new_ones(*lead, p, 1, 1)
    size = 1
    while size < p:
        blocks = p // (2 * size)
        grid = a.reshape(*lead, blocks, 2 * size, blocks, 2 * size)
        diagonal = grid.diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        lower = diagonal[..., size:, :size]
        children = inverse.reshape(*lead, blocks, 2, size, size)
        left, right = children[..., 0, :, :], children[..., 1, :, :]
        corner = -(right @ lower) @ left
        zero = torch.zeros_like(left)
        inverse = torch.cat((torch.cat((left, zero), -1), torch.cat((corner, right), -1)), -2)
        size *= 2
    return inverse.squeeze(-3)[..., :n, :n]


class _RecursiveSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        inverse = recursive_inverse(a)
        x = inverse @ b
        ctx.save_for_backward(inverse, x)
        ctx.a_shape, ctx.b_shape = a.shape, b.shape
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx, dx):
        inverse, x = ctx.saved_tensors
        db = inverse.transpose(-1, -2) @ dx
        da = -(db @ x.transpose(-1, -2)).tril(-1)
        return da.sum_to_size(ctx.a_shape), db.sum_to_size(ctx.b_shape)


def recursive_solve(a, b):
    return _RecursiveSolve.apply(a, b)


_GRAPH_CACHE = {}


class _InverseGraph:
    def __init__(self, a):
        self.a = a.detach().clone()
        torch.npu.synchronize(a.device)
        with torch.npu.stream(torch.npu.Stream(device=a.device)):
            for _ in range(3):
                recursive_inverse(self.a)
        torch.npu.synchronize(a.device)
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.inverse = recursive_inverse(self.a)

    def run(self, a):
        self.a.copy_(a)
        self.graph.replay()
        # Each outstanding solve must own its inverse. Returning the static
        # graph output would silently corrupt earlier chunks during backward.
        return self.inverse.clone()


def graphed_inverse(a):
    if a.device.type != "npu":
        return recursive_inverse(a)
    key = (
        a.device.index,
        tuple(a.shape),
        a.dtype,
        int(torch.npu.current_stream(a.device).npu_stream),
    )
    # Graph buffers must be normal tensors even if the first call is inference.
    with torch.inference_mode(False), torch.no_grad():
        if key not in _GRAPH_CACHE:
            _GRAPH_CACHE[key] = _InverseGraph(a)
        return _GRAPH_CACHE[key].run(a)


class _GraphedSolve(_RecursiveSolve):
    @staticmethod
    def forward(ctx, a, b):
        inverse = graphed_inverse(a)
        x = inverse @ b
        ctx.save_for_backward(inverse, x)
        ctx.a_shape, ctx.b_shape = a.shape, b.shape
        return x


def graphed_solve(a, b):
    return _GraphedSolve.apply(a, b)


def unit_lower_solve(a, b):
    if a.dtype not in (torch.float32, torch.float64) or b.dtype != a.dtype:
        raise TypeError(
            "Sensitive triangular systems require matching FP32, or CPU FP64 reference, tensors"
        )
    if a.ndim < 2 or a.shape[-1] != a.shape[-2] or a.shape[-1] < 1 or b.shape[-2] != a.shape[-1]:
        raise ValueError("Expected nonempty square A and matrix RHS with matching rows")
    backend = os.environ.get(
        "KVCACHE_TRIANGULAR_BACKEND", "recursive" if a.device.type == "npu" else "native"
    )
    with torch.autocast(a.device.type, enabled=False):
        if backend == "native":
            return torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
        if backend == "recursive":
            return recursive_solve(a, b)
        if backend == "graphed":
            return graphed_solve(a, b)
        raise ValueError("Unknown KVCACHE_TRIANGULAR_BACKEND: " + backend)
