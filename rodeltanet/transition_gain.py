"""Diagnostic spectral norm of the complete gamma=1 old-state map."""

import numpy as np


def transition_norm(plus, minus, cplus, cminus, key, alpha, beta):
    basis, _ = np.linalg.qr(np.stack((plus, minus), axis=-1), mode="reduced")
    projection = basis.swapaxes(-2, -1)
    plus2 = (projection @ plus[..., None]).squeeze(-1)
    minus2 = (projection @ minus[..., None]).squeeze(-1)
    key2 = (projection @ key[..., None]).squeeze(-1)
    r = (
        np.eye(2)
        + cplus[..., None, None] * plus2[..., :, None] * plus2[..., None, :]
        - cminus[..., None, None] * minus2[..., :, None] * minus2[..., None, :]
    )
    p = (r @ key2[..., None]).squeeze(-1)
    # k is spanned by the two directions in the regular case. Near zero B,
    # include k explicitly so the write factor is represented even there.
    outside = key - (basis @ key2[..., None]).squeeze(-1)
    if np.max(np.linalg.norm(outside, axis=-1)) > 1e-10:
        basis, _ = np.linalg.qr(np.stack((plus, minus, key), axis=-1), mode="reduced")
        projection = basis.swapaxes(-2, -1)
        plus2 = (projection @ plus[..., None]).squeeze(-1)
        minus2 = (projection @ minus[..., None]).squeeze(-1)
        key2 = (projection @ key[..., None]).squeeze(-1)
        r = (
            np.eye(3)
            + cplus[..., None, None] * plus2[..., :, None] * plus2[..., None, :]
            - cminus[..., None, None] * minus2[..., :, None] * minus2[..., None, :]
        )
        p = (r @ key2[..., None]).squeeze(-1)
    contract = np.eye(r.shape[-1]) - beta[..., None, None] * p[..., :, None] * p[..., None, :]
    gain = np.linalg.svd(contract @ r, compute_uv=False)[..., 0]
    return alpha * np.maximum(1.0, gain)
