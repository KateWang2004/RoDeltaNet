import numpy as np
import torch
from . import full
from .r_monitor import summary, as_double, state_at, norm, ratio, FLOOR
from .transition_gain import transition_norm

NAMES = [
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
    "upper_saturated",
    "positive_removed_fraction",
    "zero_reference",
]


class Observer:
    def __init__(self, model, old_chunks=(1, 16, 31), old_positions=(0, 31, 63)):
        self.model = model
        self.old_chunks = set(old_chunks)
        self.old_positions = old_positions
        self.hooks = []
        self.r_pending = []
        self.r_records = []
        self.old_records = []
        self.reconstruction = []
        self.rule = getattr(model, "diagnostic_rule", "raw")
        self.parameter = getattr(model, "diagnostic_parameter", 0.75)

    def __enter__(self):
        self.previous = full.OBSERVER
        full.OBSERVER = self
        for i, layer in enumerate(self.model.model.layers):

            def pre(module, args, i=i):
                self.layer = i

            self.hooks.append(layer.attn.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *args):
        full.OBSERVER = self.previous
        for h in self.hooks:
            h.remove()

    def start_window(self, index):
        self.window = index
        self.chunks = {}

    def flush(self):
        if self.r_pending:
            values = torch.cat([x[1] for x in self.r_pending]).cpu().double().numpy()
            offset = 0
            for ids, x in self.r_pending:
                n = x.shape[0]
                self.r_records.append((ids, values[offset : offset + n]))
                offset += n
            self.r_pending = []

    def observe(self, k, q, v, a, b, state, ref, z, wp, wm, cp, cm, u, ee, prefix, final):
        ci = self.chunks.get(self.layer, 0)
        self.chunks[self.layer] = ci + 1
        pp = wp.square().sum(-1)
        mm = wm.square().sum(-1)
        dp = cp * pp
        dm = cm * mm
        raw_z = (v - a[..., None] * (k @ ref)) @ ref.transpose(-1, -2)
        prod = k.norm(dim=-1) * raw_z.norm(dim=-1)
        dot = (k * raw_z).sum(-1)
        sigma = prod + dot.abs()
        den = sigma.clamp_min(FLOOR) if self.rule == "bsnorm" else torch.ones_like(sigma)
        operand = k.norm(dim=-1) * z.norm(dim=-1) + (k * z).sum(-1).abs()
        t = self.parameter * a
        pos = t * (prod + dot) / den
        neg = t * (prod - dot) / den
        sn = ref.norm(dim=(-2, -1))[..., None].expand_as(a)
        removed = torch.where(pos > 0, (pos - dp) / pos.clamp_min(FLOOR), 0.0).clamp(0, 1)
        met = torch.stack(
            (
                torch.maximum(dp, dm),
                sn,
                v.norm(dim=-1),
                den,
                (neg >= 2).float(),
                (sigma <= FLOOR).float(),
                sigma,
                operand,
                a,
                t,
                pos,
                neg,
                (pos > 1).float(),
                removed,
                (sn == 0).float(),
            ),
            -1,
        )
        if not bool(torch.isfinite(met).all()):
            raise FloatingPointError("Nonfinite diagnostic")
        self.r_pending.append(((self.window, self.layer, ci), met.detach().reshape(-1, len(NAMES))))
        if ci not in self.old_chunks:
            return
        st, uu, eee, lg, wwp, wwm, cpp, cmm, kv, vv, aa, bb, actual, rz = map(
            as_double, (state, u, ee, a.log(), wp, wm, cp, cm, k, v, a, b, final, raw_z)
        )
        rebuilt = state_at(st, uu, eee, lg, aa.shape[-1])
        self.check(rebuilt, actual)
        for posi in self.old_positions:
            if posi >= aa.shape[-1]:
                continue
            prev = state_at(st, uu, eee, lg, posi)
            ap = aa[..., posi]
            bp = bb[..., posi]
            plus = wwp[..., posi, :]
            minus = wwm[..., posi, :]
            cplus = cpp[..., posi]
            cminus = cmm[..., posi]
            pnorm = norm(prev, (-2, -1))
            base = ap[..., None, None] * prev
            dpstate = plus[..., None] * np.einsum("...k,...kv->...v", plus, prev)[..., None, :]
            dmstate = minus[..., None] * np.einsum("...k,...kv->...v", minus, prev)[..., None, :]
            correction = ap[..., None, None] * (
                cplus[..., None, None] * dpstate - cminus[..., None, None] * dmstate
            )
            key = kv[..., posi, :]
            transformed = (
                key
                + cplus[..., None] * plus * np.sum(plus * key, -1)[..., None]
                - cminus[..., None] * minus * np.sum(minus * key, -1)[..., None]
            )
            gain = transition_norm(plus, minus, cplus, cminus, key, ap, bp)
            old = base + correction
            error = vv[..., posi, :] - np.einsum("...k,...kv->...v", transformed, old)
            write = bp[..., None, None] * transformed[..., None] * error[..., None, :]
            nxt = old + write
            self.check(nxt, state_at(st, uu, eee, lg, posi + 1))
            # Sufficient statistics for a common-factual-state spectral calibration.
            zp = rz[..., posi, :]
            product = norm(key) * norm(zp)
            dotp = np.sum(key * zp, -1)
            hp = ratio(norm(np.einsum("...k,...kv->...v", plus, prev)), norm(plus) * pnorm)
            hm = ratio(norm(np.einsum("...k,...kv->...v", minus, prev)), norm(minus) * pnorm)
            hp = np.where(norm(plus) > FLOOR, hp, 0.0)
            hm = np.where(norm(minus) > FLOOR, hm, 0.0)
            shape = ap.shape
            row = dict(
                window=np.full(shape, self.window),
                layer=np.full(shape, self.layer),
                chunk=np.full(shape, ci),
                position=np.full(shape, posi),
                head=np.broadcast_to(np.arange(shape[-1]), shape),
                r_strength=np.maximum(cplus * norm(plus) ** 2, cminus * norm(minus) ** 2),
                old_r_relative=ratio(norm(correction, (-2, -1)), norm(base, (-2, -1))),
                r_change_relative=ratio(norm(correction, (-2, -1)), pnorm),
                total_change_relative=ratio(norm(nxt - prev, (-2, -1)), pnorm),
                write_relative=ratio(norm(write, (-2, -1)), pnorm),
                decay_relative=ratio(norm(base - prev, (-2, -1)), pnorm),
                state_before_norm=pnorm,
                state_after_norm=norm(nxt, (-2, -1)),
                old_transition_opnorm=gain,
                old_transition_expands=(gain > 1 + 1e-8).astype(float),
                bplus=product + dotp,
                bminus=product - dotp,
                alpha=ap,
                hplus=hp,
                hminus=hm,
            )
            self.old_records.append(row)

    def check(self, a, b):
        ab = norm(a - b, (-2, -1))
        rel = ratio(ab, norm(b, (-2, -1)))
        if not np.all(np.isfinite(ab) & ((rel < 2e-4) | (ab < 1e-8))):
            raise ValueError("Rank3 state reconstruction failed")
        self.reconstruction.append(float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0)

    def results(self):
        self.flush()
        values = np.concatenate([x[1] for x in self.r_records])
        layers = np.concatenate([np.full(x[1].shape[0], x[0][1]) for x in self.r_records])
        valid = values[:, -1] == 0

        def grouped(mask):
            return {k: summary(values[mask, i]) for i, k in enumerate(NAMES)}

        rr = dict(
            nonzero_reference=grouped(valid),
            all=grouped(slice(None)),
            by_layer={str(i): grouped(valid & (layers == i)) for i in np.unique(layers)},
        )
        old = (
            {
                k: np.concatenate([np.asarray(row[k]).reshape(-1) for row in self.old_records])
                for k in self.old_records[0]
            }
            if self.old_records
            else {}
        )
        keys = [k for k in old if k not in ("window", "layer", "chunk", "position", "head")]

        def group(mask):
            return {k: summary(old[k][mask]) for k in keys}

        ost = (
            dict(
                all=group(slice(None)),
                by_layer={str(i): group(old["layer"] == i) for i in np.unique(old["layer"])},
            )
            if old
            else dict(all={})
        )
        return (
            dict(
                R=rr,
                old_state=ost,
                rule=self.rule,
                parameter=self.parameter,
                spectral_interval=[-1, 2],
                reconstruction_checks=len(self.reconstruction),
                reconstruction_max_relative=max(self.reconstruction, default=0.0),
            ),
            old,
        )
