"""Parallel composition of affine maps along the chunk axis."""

import torch


def block_ends(matrix, bias, initial):
    """Inclusive states of ordered affine maps, with a work-efficient binary tree."""
    count = matrix.shape[2]
    if count == 1:
        return matrix @ initial.unsqueeze(2) + bias
    pairs = count // 2
    left, right = matrix[:, :, : 2 * pairs : 2], matrix[:, :, 1 : 2 * pairs : 2]
    left_bias, right_bias = bias[:, :, : 2 * pairs : 2], bias[:, :, 1 : 2 * pairs : 2]
    evens = block_ends(right @ left, right @ left_bias + right_bias, initial)
    entries = torch.cat((initial.unsqueeze(2), evens), 2)
    odds = matrix[:, :, ::2] @ entries[:, :, : (count + 1) // 2] + bias[:, :, ::2]
    paired = torch.stack((odds[:, :, :pairs], evens), 3).flatten(2, 3)
    return torch.cat((paired, odds[:, :, -1:]), 2) if count % 2 else paired


def propagated(write, read, key_end, decay, initial):
    eye = torch.eye(read.size(-1), dtype=read.dtype, device=read.device)
    matrix = decay[..., None, None] * eye - key_end.transpose(-1, -2) @ read
    ends = block_ends(matrix, key_end.transpose(-1, -2) @ write, initial)
    return torch.cat((initial.unsqueeze(2), ends[:, :, :-1]), 2), ends
