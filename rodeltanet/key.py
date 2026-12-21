"""RoDeltaNet-Key. Use the previous chunk's zero-initialized GDN exit."""

import torch

from . import stability_probe
from .parallel import propagated
from .numerics import unit_lower_solve
from .device import rng_state, restore_rng

_observations = None


@torch.no_grad()
def direction_probe(model, data, indices, device):
    """Mean relative change of the write key on fixed monitor windows."""
    global _observations
    saved, training = rng_state(device), model.training
    _observations = []
    try:
        model.eval()
        with torch.autocast(device.type, enabled=False):
            for index in indices:
                x = torch.as_tensor(data.get_window(index)[0].astype("int64"), device=device)[None]
                model(x, last_only=True)
        if len(_observations) != len(model.model.layers) * len(indices):
            raise ValueError("Incomplete key observations")
        return sum(_observations) / len(_observations)
    finally:
        _observations = None
        model.train(training)
        restore_rng(saved, device)


def previous_block_reference(k, u, g, b):
    """Construct a reference from one completed block's inputs; first block gets zero."""
    first = k.new_zeros(*k.shape[:2], 1, k.size(-1), u.size(-1))
    if k.size(2) == 1:
        return first
    k, u, g, b = (x[:, :, :-1] for x in (k, u, g, b))
    prefix = g.cumsum(-1)
    writes = b.unsqueeze(-1) * u
    pos = torch.arange(k.size(-2), device=k.device)
    decay = (
        (prefix.unsqueeze(-1) - prefix.unsqueeze(-2))
        .masked_fill(pos[:, None] <= pos[None, :], -torch.inf)
        .exp()
    )
    lower = (k @ k.mT) * b.unsqueeze(-1) * decay
    system = lower + torch.eye(k.size(-2), device=k.device, dtype=k.dtype)
    writes = unit_lower_solve(system, writes)
    end = k * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)
    return torch.cat((first, end.mT @ writes), dim=2)


def write_key(key, value, log_decay, beta, eta):
    reference = previous_block_reference(key, value, log_decay, beta)
    error = value - log_decay.exp().unsqueeze(-1) * (key @ reference)
    delta = eta * (error @ reference.mT)
    if _observations is not None:
        relative = delta.norm(dim=-1) / key.norm(dim=-1).clamp_min(1e-12)
        _observations.append(relative.mean().item())
    return key + delta


def scan(k, q, v, g, beta, eta, chunk=64):
    """Scan the main state across all chunks. Only the reference resets."""
    if chunk != 64 or k.dtype != torch.float32 or k.size(2) % chunk:
        raise ValueError("RoDeltaNet-Key requires complete 64-token chunks in FP32")
    b, h, t, d = k.shape
    dv = v.shape[-1]
    c = (t + chunk - 1) // chunk

    def blocks(x):
        tail = (0, c * chunk - t) if x.ndim == 3 else (0, 0, 0, c * chunk - t)
        return torch.nn.functional.pad(x, tail).reshape(b, h, c, chunk, *x.shape[3:])

    q, k, v, g, beta = map(blocks, (q, k, v, g, beta))
    write_keys = write_key(k, v, g, beta, eta)
    s = k.new_zeros(b, h, d, dv)
    prefix = g.cumsum(-1)
    exp_prefix = prefix.exp()
    idx = torch.arange(chunk, device=k.device)
    lower = idx[:, None] > idx[None, :]
    decay = (
        (prefix[..., :, None] - prefix[..., None, :])
        .masked_fill(idx[:, None] < idx[None, :], -torch.inf)
        .exp()
    )
    system = ((k @ write_keys.transpose(-1, -2)) * decay * beta[..., :, None]).masked_fill(
        ~lower, 0
    )
    system = system + torch.eye(chunk, dtype=k.dtype, device=k.device)
    rhs = torch.cat((beta[..., None] * v, (beta * exp_prefix)[..., None] * k), -1)
    uw = unit_lower_solve(system, rhs)
    k_end = write_keys * (prefix[..., -1:] - prefix).exp()[..., None]
    states, ends = propagated(uw[..., :dv], uw[..., dv:], k_end, exp_prefix[..., -1], s)
    values = uw[..., :dv] - uw[..., dv:] @ states
    s = ends[:, :, -1]
    out = (
        exp_prefix[..., None] * (q @ states) + ((q @ write_keys.transpose(-1, -2)) * decay) @ values
    )
    out = out.reshape(b, h, t, dv)
    stability_probe.record(out, s)
    return out, s.reshape(b * h, d, dv)
