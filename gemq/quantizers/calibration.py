"""Grouped GEMQ calibration with the original per-window normalization."""
import math
from collections import defaultdict
from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F


class _Captured(Exception):
    pass


def _add_group(pairs):
    # Never pad tokens or combine windows. Both can change the original sum.
    dim = pairs[0][1].size(-1)
    limit = max(1, min(4, (256 << 20) // (4 * dim * dim)))
    for start in range(0, len(pairs), limit):
        chunk = pairs[start:start + limit]
        if len(chunk) == 1:
            q, x = chunk[0]
            q.add_batch(x)
            continue
        x = torch.stack([v for _, v in chunk])
        if torch.isnan(x).any():
            raise ValueError("NaN in expert calibration")
        normalized = math.sqrt(2. / (chunk[0][0].nsamples + 1)) * x.float()
        grams = torch.bmm(normalized.transpose(1, 2), normalized)
        for (q, _), gram in zip(chunk, grams):
            q.H *= q.nsamples / (q.nsamples + 1)
            q.nsamples += 1
            q.H += gram


def fused_statistics(block, hidden, quantizers):
    hidden = hidden.detach().reshape(-1, hidden.shape[-1])
    selected = block.gate(hidden)[2]
    # A stable sort preserves the token order of per-expert nonzero().
    ids = selected.flatten()
    order = ids.argsort(stable=True) // selected.size(-1)
    counts = torch.bincount(ids, minlength=len(block.experts.gate_up_proj)).tolist()
    groups = defaultdict(list)
    for e, tokens in enumerate(order.split(counts)):
        if not len(tokens) or e not in quantizers:
            continue
        x = hidden[tokens]
        gate, up = F.linear(x, block.experts.gate_up_proj[e]).chunk(2, dim=-1)
        down = block.experts.act_fn(gate) * up
        for name, inp in (("gate_up_proj", x), ("down_proj", down)):
            q = quantizers[e][name]
            groups[name, inp.shape, q.nsamples].append((q, inp))
    for pairs in groups.values():
        _add_group(pairs)


def collect(layer, linears, quantizers, block, fused, batches, kwargs):
    """Reuse identical input histories. Split before updating if two inputs diverge."""
    seen = {}

    def capture(name, module, inputs):
        x = inputs[0]
        q = quantizers[name]
        # Distinct histories may never re-merge on the basis of a single window.
        previous = q.H if q.nsamples else None
        key = (previous, x, x._version if not x.is_inference() else None)
        if key in seen:
            q.H, q.nsamples = seen[key]
        else:
            if previous is not None and previous in shared:
                q.H = previous.clone()
            q.add_batch(x.detach())
            seen[key] = q.H, q.nsamples
        pending.discard(name)

    def routed(module, inputs):
        fused_statistics(module, inputs[0], fused)
        if not pending:
            # No shared or gate projection still needs this forward.
            raise _Captured

    with ExitStack() as hooks:
        for name in quantizers:
            hooks.enter_context(linears[name].register_forward_pre_hook(partial(capture, name)))
        if fused is not None:
            hooks.enter_context(block.register_forward_pre_hook(routed))
        for batch in batches:
            pending = set(quantizers)
            seen.clear()
            shared, unique = set(), set()
            for q in quantizers.values():
                if q.H in unique:
                    shared.add(q.H)
                unique.add(q.H)
            try:
                layer(batch, **kwargs)
            except _Captured:
                pass
