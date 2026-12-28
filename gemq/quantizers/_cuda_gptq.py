"""Aligned CUDA grids and warp solves preserving GEMQ rounding and raw codes."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _kernel(W, H, S, Z, Codes, Errors, stride, MAXIMUM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 128)
    x = tl.load(W + row * stride + cols)
    s = tl.load(S + row).to(tl.float32)
    z = tl.load(Z + row).to(tl.float32)
    codes = tl.full((128,), 0.0, tl.float32)
    errors = tl.full((128,), 0.0, tl.float32)
    for j in tl.range(128, loop_unroll_factor=1):
        value = tl.sum(tl.where(cols == j, x, 0.0), axis=0)
        if MAXIMUM == 1:
            code = (value >= 0).to(tl.float32)
        else:
            code = libdevice.rint(tl.div_rn(value, s) + z)
            code = tl.where(code < 0.0, 0.0, tl.where(code > MAXIMUM, MAXIMUM, code))
        error = tl.div_rn(value - (code - z) * s, tl.load(H + j * 129))
        codes = tl.where(cols == j, code, codes)
        errors = tl.where(cols == j, error, errors)
        x = tl.where(cols > j, x - error * tl.load(H + j * 128 + cols), x)
    tl.store(Codes + row * 128 + cols, codes)
    tl.store(Errors + row * 128 + cols, errors)


def compensate(w, h, scales, zeros, maximum):
    codes = torch.empty(w.shape, dtype=w.dtype, device=w.device)
    errors = torch.empty_like(codes)
    _kernel[(len(w),)](w, h.contiguous(), scales.contiguous(), zeros.contiguous(),
                       codes, errors, w.stride(0), maximum, num_warps=1, enable_fp_fusion=False)
    return codes, errors


@triton.jit
def _residuals(X, Scale, Zero, Out, rows, stride, MAXIMUM: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * rows + row
    cols = tl.arange(0, 128)
    x = tl.load(X + row * stride + cols).to(tl.float32)
    s = tl.load(Scale + i).to(tl.float32)
    z = tl.load(Zero + i).to(tl.float32)
    # GEMQ rounds each PyTorch operation to the grid dtype, including division.
    scaled = tl.div_rn(x, s)
    if HALF:
        scaled = scaled.to(tl.float16).to(tl.float32)
    offset = scaled + z
    if HALF:
        offset = offset.to(tl.float16).to(tl.float32)
    code = libdevice.rint(offset)
    code = tl.where(code < 0.0, 0.0, tl.where(code > MAXIMUM, MAXIMUM, code))
    shift = code - z
    if HALF:
        shift = shift.to(tl.float16).to(tl.float32)
    restored = shift * s
    if HALF:
        restored = restored.to(tl.float16).to(tl.float32)
    tl.store(Out + i * 128 + cols, tl.abs(restored - x))


def residuals(x, scales, zeros, maximum):
    result = x.new_empty((len(scales), len(x), 128))
    _residuals[(len(x), len(scales))](x, scales.contiguous(), zeros.contiguous(),
        result, len(x), x.stride(0), maximum, x.dtype == torch.float16,
        num_warps=1, enable_fp_fusion=False)
    return result
