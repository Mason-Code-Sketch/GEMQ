"""Opt-in GPTQ kernels. GEMQ owns the grid, Hessian and checkpoint formats."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from functools import lru_cache
from itertools import cycle

import torch

from gemq.quantizers.hessian import inverse_hessian_factor


@lru_cache(maxsize=16)
def _factors(device, values):
    return torch.tensor(values, device=device, dtype=torch.float32)


def batched_grid(x, low, high, maximum, factors, scales, zeros):
    """Score the original factors in order. Reproduce strictly-less-than updates."""
    if isinstance(factors, list):
        # Python scalars multiply half tensors in FP32 before rounding.
        factors = _factors(x.device, tuple(factors))
    factors = factors[:, None]
    lo = (factors * low.T).to(x.dtype)
    hi = (factors * high.T).to(x.dtype)
    s = (hi - lo) / maximum
    z = -lo / s
    # Limit candidate scratch space even for the large fused gate/up projection.
    tile = max(1, (8 << 20) // x.numel())
    costs = []
    for a, b in zip(s.split(tile), z.split(tile)):
        if (x.is_cuda and x.stride(1) == 1 and x.size(1) == 128
                and torch.cuda.get_device_capability(x.device)[0] >= 8):
            from gemq.quantizers._cuda_gptq import residuals
            residual = residuals(x, a, b, maximum)
        else:
            residual = (x / a[..., None] + b[..., None]).round_().clamp_(0, maximum)
            residual.sub_(b[..., None]).mul_(a[..., None]).sub_(x).abs_()
        costs.append(residual.pow_(2.4).sum(-1))
    costs = torch.cat(costs)
    costs.masked_fill_(costs.isnan(), float("inf"))
    best, idx = costs.min(0)
    valid = best.isfinite()[:, None]
    return (torch.where(valid, s.gather(0, idx[None]).T, scales),
            torch.where(valid, z.gather(0, idx[None]).T, zeros), maximum)


def _block(q, w, h, scales, zeros, maximum):
    # Mixtral low bits have only *inter*-block feedback. All columns are independent.
    if q.mcmoe_rules and q.nbits <= 3:
        codes = q.quantize_vector(w, scales, zeros, maximum).float()
        return codes, (w - (codes - zeros) * scales) / h.diagonal()
    if (w.is_cuda and not torch.backends.cuda.matmul.allow_tf32
            and not torch.is_autocast_enabled("cuda")
            and torch.cuda.get_device_capability(w.device)[0] >= 8):
        from gemq.quantizers._cuda_gptq import compensate
        return compensate(w, h, scales, zeros, maximum)
    x = w.clone()
    codes, errors = torch.empty_like(x), torch.empty_like(x)
    for j in range(x.size(1)):
        col = x[:, j:j+1]
        code = q.quantize_vector(col, scales, zeros, maximum).float()
        error = (col - (code - zeros) * scales) / h[j, j]
        codes[:, j:j+1] = code
        errors[:, j:j+1] = error
        x[:, j:] -= error @ h[j:j+1, j:]
    return codes, errors


def aligned(q):
    return (q.blocksize == q.groupsize == 128 and q.columns % 128 == 0
            and 1 <= q.nbits <= 4 and q.grid_dtype in (torch.float16, torch.float32))


def solve(q, factor=None):
    if not aligned(q):
        return q.quantize()
    if factor is None:
        factor = inverse_hessian_factor(q.H, q.percdamp)
    w = q.W.to(torch.float32, copy=True)
    codes = torch.empty_like(w)
    scales, zeros = [], []
    for start in range(0, q.columns, 128):
        end = start + 128
        block = w[:, start:end]
        s, z, maximum = q.find_params(block, batched=True)
        scales.append(s)
        zeros.append(z)
        code, errors = _block(q, block, factor[start:end, start:end], s, z, maximum)
        codes[:, start:end] = code
        if end < q.columns:
            w[:, end:] -= errors @ factor[start:end, end:]
    return (codes.to(q.W.dtype).reshape(-1, 128),
            torch.cat(scales, 1).reshape(-1, 1),
            torch.cat(zeros, 1).reshape(-1, 1))


def _parallel_jobs(groups):
    """Keep an expert's distinct Hessian groups on one device, without merging them."""
    jobs = defaultdict(list)
    expert_names = {"experts", "shared_expert", "shared_experts"}
    for signature, group in groups.items():
        key = group[0][0]
        if isinstance(key, tuple):  # Fused experts use (expert_id, projection).
            owner = key[0]
        elif isinstance(key, str) and expert_names.intersection(key.split(".")):
            owner = key.rpartition(".")[0]
        else:
            owner = signature
        jobs[owner].append(group)
    return jobs.values()


@torch.no_grad()
def _worker(job, device, *, parallel=False):
    result = []
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        for group in job:
            first = group[0][1]
            factor = inverse_hessian_factor(first.H.to(device), first.percdamp) if aligned(first) else None
            for key, original in group:
                q = copy(original)
                q.W = original.W.to(device, copy=not aligned(original))
                if factor is None:
                    q.H = original.H.to(device)
                result.append((key, tuple(v.to(original.W.device) for v in solve(q, factor))))
            del factor, q
        if parallel and device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
    return result


def solve_groups(quantizers, devices):
    """Solve shared Hessians together with at most one job in flight per GPU."""
    groups = defaultdict(list)
    for key, q in quantizers.items():
        groups[q.H, q.percdamp, aligned(q)].append((key, q))
    if len(devices) == 1:
        for group in groups.values():
            yield from _worker([group], devices[0])
        return
    if devices[0].type == "cuda":
        torch.cuda.current_stream(devices[0]).synchronize()
    pending = deque()
    with ThreadPoolExecutor(len(devices)) as pool:
        for job, device in zip(_parallel_jobs(groups), cycle(devices)):
            if len(pending) == len(devices):
                yield from pending.popleft().result()
            pending.append(pool.submit(_worker, job, device, parallel=True))
        for future in pending:
            yield from future.result()
