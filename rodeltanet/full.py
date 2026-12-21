"""RoDeltaNet. Carry a full GDN reference and apply the rank-three update."""

import torch
from torch.nn.functional import pad

from . import stability_probe
from .parallel import propagated
from .numerics import unit_lower_solve

OBSERVER = None


def factors(k, z, t, upper):
    nk = k.norm(dim=-1, keepdim=True)
    nz = z.norm(dim=-1, keepdim=True)
    valid = (nk > 0) & (nz > 0)
    ratio = (torch.where(valid, nz, 1.0) / torch.where(valid, nk, 1.0)).sqrt()
    wp = torch.where(valid, ratio * k + z / ratio, 0.0)
    wm = torch.where(valid, ratio * k - z / ratio, 0.0)
    pp, mm = wp.square().sum(-1), wm.square().sum(-1)
    cp = (
        t / 2 if upper is None else torch.minimum(t / 2, (upper - 1) / torch.where(pp > 0, pp, 1.0))
    )
    cm = (t / 2) / (t * mm / 4).clamp_min(1)
    return wp, wm, cp, cm


def transform(v, wp, wm, cp, cm):
    return (
        v
        + cp[..., None] * wp * (wp * v).sum(-1, keepdim=True)
        - cm[..., None] * wm * (wm * v).sum(-1, keepdim=True)
    )


def scan(
    x,
    y,
    v,
    log_alpha,
    beta,
    method="rku_clip",
    eta=0.0,
    chunk_size=64,
    lam=0.99,
    cache=None,
    checkpoint_chunks=False,
    state_gamma=1.0,
):
    if method != "rku_clip" or state_gamma != 1.0 or checkpoint_chunks:
        raise ValueError("Expected the full-gradient RKU 1x pretraining rule")
    batch, heads, length, width = x.shape
    value_width = v.size(-1)
    if cache is None:
        main = x.new_zeros(batch, heads, width, value_width)
        predictor, anchor, offset = main, main, 0
    else:
        main, predictor, anchor, offset = cache
    if offset and length > chunk_size - offset:
        first = chunk_size - offset
        parts = [
            torch.split(t, [first, length - first], dim=-2 if i < 3 else -1)
            for i, t in enumerate((x, y, v, log_alpha, beta))
        ]
        a, state = scan(*(p[0] for p in parts), method, eta, chunk_size, cache=cache)
        b, state = scan(*(p[1] for p in parts), method, eta, chunk_size, cache=state)
        return torch.cat((a, b), -2), state
    n = min(length, chunk_size)
    count = (length + n - 1) // n

    def blocks(t):
        tail = count * n - length
        if tail:
            t = pad(t, (0, 0, 0, tail) if t.ndim == 4 else (0, tail))
        return t.reshape(batch, heads, count, n, *t.shape[3:])

    k, q, value, g, b = map(blocks, (x, y, v, log_alpha, beta))
    prefix = g.cumsum(-1)
    gamma = prefix.exp()
    end_weight = (prefix[..., -1:] - prefix).exp()
    end_decay = gamma[..., -1]
    indices = torch.arange(n, device=k.device)
    lower = indices[:, None] > indices[None, :]
    decay = (
        (prefix[..., :, None] - prefix[..., None, :])
        .masked_fill(indices[:, None] < indices[None, :], -torch.inf)
        .exp()
    )
    eye = torch.eye(n, device=k.device, dtype=k.dtype)
    system = ((k @ k.transpose(-1, -2)) * decay * b[..., None]).masked_fill(~lower, 0) + eye
    solution = unit_lower_solve(
        system, torch.cat((b[..., None] * value, (b * gamma)[..., None] * k), -1)
    )
    refs, g_ends = propagated(
        solution[..., :value_width],
        solution[..., value_width:],
        k * end_weight[..., None],
        end_decay,
        predictor,
    )
    if offset:
        refs = anchor.unsqueeze(2)
    alpha = g.exp()
    z = (value - alpha[..., None] * (k @ refs)) @ refs.transpose(-1, -2)
    denominator = (k.norm(dim=-1) * z.norm(dim=-1) + (k * z).sum(-1).abs()).clamp_min(1e-12)
    z = z / denominator[..., None]
    wp, wm, cp, cm = factors(k, z, eta * alpha, 2.0)
    p = transform(k, wp, wm, cp, cm)
    query = transform(q, wp, wm, cp, cm)
    op = transform(p, wp, wm, cp, cm)
    columns = torch.stack((wp, wm, p), -2)
    u = columns.flatten(-3, -2)
    read = torch.stack(
        (-(alpha * cp)[..., None] * wp, (alpha * cm)[..., None] * wm, (alpha * b)[..., None] * op),
        -2,
    )
    dd = torch.stack((torch.zeros_like(value), torch.zeros_like(value), b[..., None] * value), -2)
    before = torch.cat((torch.zeros_like(prefix[..., :1]), prefix[..., :-1]), -1)
    pre_decay = (before[..., :, None] - prefix[..., None, :]).masked_fill(~lower, -torch.inf).exp()
    pair = (read.flatten(-3, -2) @ u.transpose(-1, -2)).unflatten(-2, (n, 3)).unflatten(-1, (n, 3))
    system = (pair * pre_decay[..., :, None, :, None]).flatten(-4, -3).flatten(-2, -1)
    system = system + torch.eye(3 * n, dtype=k.dtype, device=k.device)
    rhs = torch.cat((dd, before.exp()[..., None, None] * read), -1).flatten(-3, -2)
    solution = unit_lower_solve(system, rhs)
    local, entrance = solution.split((value_width, width), -1)
    key_end = (columns * end_weight[..., None, None]).flatten(-3, -2)
    starts, ends = propagated(local, entrance, key_end, end_decay, main)
    writes = local - entrance @ starts
    weights = (query @ u.transpose(-1, -2)).unflatten(-1, (n, 3)) * decay[..., None]
    output = gamma[..., None] * (query @ starts) + weights.flatten(-2, -1) @ writes
    stability_probe.record(output, ends)
    if OBSERVER is not None:
        args = (
            k,
            q,
            value,
            alpha,
            b,
            starts,
            refs,
            z,
            wp,
            wm,
            cp,
            cm,
            columns.transpose(-2, -1),
            writes.unflatten(-2, (n, 3)),
            prefix,
            ends,
        )
        for tensors in zip(*(a.unbind(2) for a in args)):
            OBSERVER.observe(*tensors)
    return output.flatten(2, 3)[:, :, :length], (
        ends[:, :, -1],
        g_ends[:, :, -1],
        refs[:, :, -1],
        (offset + length) % chunk_size,
    )
