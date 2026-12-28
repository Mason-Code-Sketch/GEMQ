"""Grouped GEMQ calibration with the original per-window normalization."""
import math
from collections import defaultdict
from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F


class _Captured(Exception):
    pass


def _active_windows(ids, batch_size, experts):
    # Each expert counts once per window that sent it any tokens.
    mask = ids.new_zeros((batch_size, experts), dtype=torch.bool)
    mask.scatter_(1, ids.reshape(batch_size, -1).long(), True)
    return mask.sum(0).tolist()


def _add_group(pairs, windows):
    dim = pairs[0][1].size(-1)
    limit = max(1, min(4, (256 << 20) // (4 * dim * dim)))
    for start in range(0, len(pairs), limit):
        chunk = pairs[start:start + limit]
        if len(chunk) == 1:
            q, x = chunk[0]
            q.add_batch(x, window_count=windows)
            continue
        x = torch.stack([v for _, v in chunk])
        if torch.isnan(x).any():
            raise ValueError("NaN in expert calibration")
        normalized = math.sqrt(2. / (chunk[0][0].nsamples + windows)) * x.float()
        grams = torch.bmm(normalized.transpose(1, 2), normalized)
        for (q, _), gram in zip(chunk, grams):
            q.H *= q.nsamples / (q.nsamples + windows)
            q.nsamples += windows
            q.H += gram


def fused_statistics(block, hidden, quantizers):
    batch_size = hidden.shape[0] if hidden.ndim == 3 else 1
    hidden = hidden.detach().reshape(-1, hidden.shape[-1])
    selected = block.gate(hidden)[2]
    # A stable sort preserves the token order of per-expert nonzero().
    ids = selected.flatten()
    order = ids.argsort(stable=True) // selected.size(-1)
    counts = torch.bincount(ids, minlength=len(block.experts.gate_up_proj)).tolist()
    active = _active_windows(ids, batch_size, len(counts)) if batch_size > 1 else None
    groups = defaultdict(list)
    for e, tokens in enumerate(order.split(counts)):
        if not len(tokens) or e not in quantizers:
            continue
        x = hidden[tokens]
        gate, up = F.linear(x, block.experts.gate_up_proj[e]).chunk(2, dim=-1)
        down = block.experts.act_fn(gate) * up
        for name, inp in (("gate_up_proj", x), ("down_proj", down)):
            q = quantizers[e][name]
            windows = active[e] if active is not None else 1
            groups[name, inp.shape, q.nsamples, windows].append((q, inp))
    for (_, _, _, windows), pairs in groups.items():
        _add_group(pairs, windows)


def collect(layer, linears, quantizers, block, fused, batches, kwargs):
    """Reuse identical input histories. Split before updating if two inputs diverge."""
    seen = {}
    expert_windows = {}

    def count_routes(module, inputs, output):
        # The DeepSeek remote gate returns one row of indices per token.
        expert_windows.update(enumerate(_active_windows(output[0], len(batch), len(block.experts))))

    def capture(name, module, inputs):
        x = inputs[0]
        q = quantizers[name]
        # Distinct histories may never re-merge on the basis of a single window.
        previous = q.H if q.nsamples else None
        windows = len(batch) if batch.ndim == 3 else 1
        if expert_windows and ".experts." in name:
            index = int(name.split(".experts.")[1].split(".")[0])
            windows = expert_windows[index]
        key = (previous, x, x._version if not x.is_inference() else None, windows)
        if key in seen:
            q.H, q.nsamples = seen[key]
        else:
            if previous is not None and previous in shared:
                q.H = previous.clone()
            q.add_batch(x.detach(), window_count=windows)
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
        elif block is not None:
            hooks.enter_context(block.gate.register_forward_hook(count_routes))
        for batch in batches:
            expert_windows.clear()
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
