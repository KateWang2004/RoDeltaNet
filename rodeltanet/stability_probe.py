"""Device-only chunk maxima, drained once per optimizer update; no RNG use."""

import math
import torch

_rows = []
_step = 0
_last = None
_active = False


def begin(step):
    global _rows, _step, _last, _active
    _rows = []
    _step = int(step)
    _last = None
    _active = True


@torch.no_grad()
def record(output, state):
    if _active:
        _rows.append(torch.stack((state.detach().abs().amax(), output.detach().abs().amax())))


def report():
    global _rows, _last, _active
    _active = False
    if not _rows:
        return _last or dict(attempted_step=_step, chunks=0, nonfinite=False)
    a = torch.stack(_rows).float().cpu()
    _rows = []
    valid = torch.isfinite(a)
    bad = (~valid.all(-1)).nonzero().flatten().tolist()

    def maxfinite(column):
        x = a[:, column]
        v = x[torch.isfinite(x)]
        return float(v.max()) if v.numel() else None

    _last = dict(
        attempted_step=_step,
        chunks=int(a.shape[0]),
        nonfinite=bool(bad),
        first_nonfinite_chunk_index=bad[0] if bad else None,
        nonfinite_chunk_count=len(bad),
        state_maxabs_finite=maxfinite(0),
        output_maxabs_finite=maxfinite(1),
        saw_nan=bool(torch.isnan(a).any()),
        saw_inf=bool(torch.isinf(a).any()),
    )
    return _last
