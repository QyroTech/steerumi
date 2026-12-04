"""Triton kernels for the H20 pi0.5 sampler (umi_h20_sampler).

Every element-wise kernel rounds at the same points as the eager PyTorch code it replaces and is
launched with enable_fp_fusion=False, so the compiler cannot contract a*b+c into one FMA. What
remains different from eager is summation order inside reductions and dot products.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# --------------------------------------------------------------------------------------------
# Fused (residual-add +) RMSNorm / adaRMS. Same fp32 math as GemmaRMSNorm:
#   var = mean(x.float()^2); n = x * rsqrt(var + eps)  (fp32)
#   plain:    y = n * (1 + w)                      -> bf16
#   adaptive: y = n * (1 + scale) + shift          -> bf16 ; gate passes through
# With residual: x = res + y_prev * gate_prev (bf16 ops, rounded like the eager code) is
# computed first and also written out as the new residual stream.
# --------------------------------------------------------------------------------------------


@triton.jit
def _ada_rms_kernel(
    X,
    RES,
    Y_IN,
    GATE_IN,
    OUT_RES,
    OUT,
    ONE_PLUS_SCALE,
    SHIFT,
    W,
    stride_row,
    D,
    rows_per_cond,
    eps,
    HAS_RES: tl.constexpr,
    HAS_GATE: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    msk = offs < D
    if HAS_RES:
        r = tl.load(RES + row * stride_row + offs, mask=msk, other=0.0)
        y = tl.load(Y_IN + row * stride_row + offs, mask=msk, other=0.0)
        if HAS_GATE:
            c = row // rows_per_cond
            g = tl.load(GATE_IN + c * D + offs, mask=msk, other=0.0)
            y = (y * g).to(r.dtype)  # bf16 multiply, rounded like eager
        x = (r + y).to(r.dtype)  # bf16 add, rounded like eager
        tl.store(OUT_RES + row * stride_row + offs, x, mask=msk)
    else:
        x = tl.load(X + row * stride_row + offs, mask=msk, other=0.0)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / D
    n = xf * tl.math.rsqrt(var + eps)
    if ADAPTIVE:
        c = row // rows_per_cond
        ops = tl.load(ONE_PLUS_SCALE + c * D + offs, mask=msk, other=0.0)
        sh = tl.load(SHIFT + c * D + offs, mask=msk, other=0.0)
        out = n * ops + sh
    else:
        w = tl.load(W + offs, mask=msk, other=0.0).to(tl.float32)
        out = n * (1.0 + w)
    tl.store(OUT + row * stride_row + offs, out.to(OUT.dtype.element_ty), mask=msk)


def ada_rms(
    x,
    *,
    eps,
    one_plus_scale=None,
    shift=None,
    weight=None,
    residual=None,
    y=None,
    gate=None,
    rows_per_cond=1,
    out=None,
    out_res=None,
):
    """x / residual / y: [..., D] bf16 contiguous. Adaptive if one_plus_scale is given
    (shape [C, D] fp32, row r uses cond r // rows_per_cond). Returns (normed, new_residual)."""
    D = x.shape[-1] if x is not None else residual.shape[-1]
    ref = x if x is not None else residual
    rows = ref.numel() // D
    if out is None:
        out = torch.empty_like(ref)
    has_res = residual is not None
    if has_res and out_res is None:
        out_res = torch.empty_like(residual)
    BLOCK_D = triton.next_power_of_2(D)
    dummy = ref
    _ada_rms_kernel[(rows,)](
        x if x is not None else dummy,
        residual if has_res else dummy,
        y if has_res else dummy,
        gate if gate is not None else dummy,
        out_res if has_res else dummy,
        out,
        one_plus_scale if one_plus_scale is not None else dummy,
        shift if shift is not None else dummy,
        weight if weight is not None else dummy,
        D,
        D,
        rows_per_cond,
        eps,
        HAS_RES=has_res,
        HAS_GATE=gate is not None,
        ADAPTIVE=one_plus_scale is not None,
        BLOCK_D=BLOCK_D,
        num_warps=4 if D <= 2048 else 8,
        enable_fp_fusion=False,
    )
    return out, out_res


# --------------------------------------------------------------------------------------------
# Fused RoPE for Q and K (Gemma rotate_half convention) + K/V scatter into the KV buffer.
#   q_out[h, i] = q*cos + rotate_half(q)*sin   (bf16 ops like eager)
# Input is the fused qkv projection [B, L, (NH + 2) * D] (q heads, then k, then v).
# --------------------------------------------------------------------------------------------


@triton.jit
def _rope_qkv_kernel(
    QKV,
    COS,
    SIN,
    QOUT,
    KBUF,
    VBUF,
    L,
    kv_row_offset,
    stride_qkv_b,
    stride_qkv_l,
    stride_cos_b,
    stride_cos_l,
    stride_qo_b,
    stride_qo_h,
    stride_qo_l,
    stride_kb_b,
    stride_kb_l,
    stride_vb_b,
    stride_vb_l,
    stride_kb_h,
    stride_vb_h,
    NH: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    KV_REP: tl.constexpr,
):
    pid = tl.program_id(0)  # over B*L
    b = pid // L
    l = pid % L
    half = HALF
    offs = tl.arange(0, HALF)
    c_base = COS + b * stride_cos_b + l * stride_cos_l
    s_base = SIN + b * stride_cos_b + l * stride_cos_l
    c1 = tl.load(c_base + offs)
    c2 = tl.load(c_base + half + offs)
    s1 = tl.load(s_base + offs)
    s2 = tl.load(s_base + half + offs)
    row = QKV + b * stride_qkv_b + l * stride_qkv_l
    for h in tl.static_range(NH + 1):
        x1 = tl.load(row + h * D + offs)
        x2 = tl.load(row + h * D + half + offs)
        # eager: q*cos + cat(-x2, x1)*sin, each op rounded to bf16
        o1 = ((x1 * c1).to(x1.dtype) + ((-x2) * s1).to(x1.dtype)).to(x1.dtype)
        o2 = ((x2 * c2).to(x1.dtype) + (x1 * s2).to(x1.dtype)).to(x1.dtype)
        if h < NH:
            qo = QOUT + b * stride_qo_b + h * stride_qo_h + l * stride_qo_l
            tl.store(qo + offs, o1)
            tl.store(qo + half + offs, o2)
        else:
            for r in tl.static_range(KV_REP):
                ko = KBUF + b * stride_kb_b + r * stride_kb_h + (kv_row_offset + l) * stride_kb_l
                tl.store(ko + offs, o1)
                tl.store(ko + half + offs, o2)
    v1 = tl.load(row + (NH + 1) * D + offs)
    v2 = tl.load(row + (NH + 1) * D + half + offs)
    for r in tl.static_range(KV_REP):
        vo = VBUF + b * stride_vb_b + r * stride_vb_h + (kv_row_offset + l) * stride_vb_l
        tl.store(vo + offs, v1)
        tl.store(vo + half + offs, v2)


def rope_qkv(qkv, cos, sin, kbuf, vbuf, kv_row_offset, num_heads, head_dim, q_out=None):
    """qkv [B, L, (NH+2)*D] bf16; cos/sin [B, L, D] bf16; kbuf/vbuf [B, R, Ltot, D].
    Writes rotated K and raw V at rows [kv_row_offset, kv_row_offset+L) of every one of the R head
    slots; returns rotated q as [B, NH, L, D]."""
    B, L, _ = qkv.shape
    if q_out is None:
        q_out = torch.empty(B, num_heads, L, head_dim, device=qkv.device, dtype=qkv.dtype)
    R = kbuf.shape[1]
    _rope_qkv_kernel[(B * L,)](
        qkv,
        cos,
        sin,
        q_out,
        kbuf,
        vbuf,
        L,
        kv_row_offset,
        qkv.stride(0),
        qkv.stride(1),
        cos.stride(0),
        cos.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        kbuf.stride(0),
        kbuf.stride(2),
        vbuf.stride(0),
        vbuf.stride(2),
        kbuf.stride(1),
        vbuf.stride(1),
        NH=num_heads,
        D=head_dim,
        HALF=head_dim // 2,
        KV_REP=R,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q_out


# --------------------------------------------------------------------------------------------
# GeGLU: out = gelu_tanh(gate) * up on the fused [.., 2*F] gate|up projection (bf16 like eager:
# gelu computed in fp32 inside the op and rounded, then the bf16 multiply).
# --------------------------------------------------------------------------------------------


@triton.jit
def _geglu_kernel(GU, OUT, F, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < n_elem
    row = offs // F
    col = offs % F
    g = tl.load(GU + row * (2 * F) + col, mask=msk, other=0.0)
    u = tl.load(GU + row * (2 * F) + F + col, mask=msk, other=0.0)
    gf = g.to(tl.float32)
    # gelu tanh approximation (PyTorch GeluCUDAKernelImpl, approximate='tanh'), fp32 internally
    k0 = 0.7978845608028654
    k1 = 0.044715
    inner = k0 * (gf + k1 * gf * gf * gf)
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0  # tanh
    a = (0.5 * gf * (1.0 + t)).to(g.dtype)
    tl.store(OUT + offs, (a * u).to(g.dtype), mask=msk)


def geglu(gu, out=None):
    F_ = gu.shape[-1] // 2
    rows = gu.numel() // (2 * F_)
    if out is None:
        out = torch.empty(*gu.shape[:-1], F_, device=gu.device, dtype=gu.dtype)
    n = rows * F_
    BLOCK = 2048
    _geglu_kernel[(triton.cdiv(n, BLOCK),)](gu, out, F_, n, BLOCK=BLOCK, num_warps=8, enable_fp_fusion=False)
    return out


# --------------------------------------------------------------------------------------------
# Multi-query attention (all query heads share one K/V head) with the eager rounding points.
#
# eager_attention_forward rounds at fixed points:
#   s = bf16( q @ k^T )          (GEMM, fp32 accumulate, bf16 output)
#   s = bf16( s * scaling )      (scaling = 1/16 for head_dim 256 -> exact)
#   p = bf16( softmax_fp32(s) )  (normalised probabilities rounded to bf16)
#   o = bf16( p @ v )            (GEMM, fp32 accumulate, bf16 output)
# This kernel reproduces every one of them (a single-pass flash kernel would keep s in fp32 and
# round the un-normalised exp terms instead). It makes three passes over the keys: global row max,
# then sum of exp(s - max), then the normalised probabilities times V. The remaining differences
# from eager are the summation orders of the dot products and of the softmax max/sum.
# Query heads are folded into the M dimension so each K/V tile serves every head. No mask: the
# caller passes only valid keys.
# --------------------------------------------------------------------------------------------


@triton.jit
def _mqa_eager_rounding(
    Q,
    K,
    V,
    Out,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_od,
    LQ,
    LK,
    scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    MQ = NUM_HEADS * LQ
    row_ok = rows < MQ
    head = rows // LQ
    qi = rows % LQ
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        Q + pid_b * stride_qb + head[:, None] * stride_qh + qi[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=row_ok[:, None],
        other=0.0,
    )
    offs_n0 = tl.arange(0, BLOCK_N)
    # pass 1: global row max and sum of exp(s - max), s rounded exactly like eager
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    for start in range(0, LK, BLOCK_N):
        offs_n = start + offs_n0
        n_ok = offs_n < LK
        k = tl.load(
            K + pid_b * stride_kb + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=n_ok[None, :],
            other=0.0,
        )
        s = tl.dot(q, k).to(tl.bfloat16)  # matmul output rounded to bf16
        s = (s.to(tl.float32) * scale).to(tl.bfloat16)  # bf16 * scaling (exact for 1/16)
        s = tl.where(n_ok[None, :], s.to(tl.float32), float("-inf"))
        m_i = tl.maximum(m_i, tl.max(s, 1))
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    for start in range(0, LK, BLOCK_N):
        offs_n = start + offs_n0
        n_ok = offs_n < LK
        k = tl.load(
            K + pid_b * stride_kb + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=n_ok[None, :],
            other=0.0,
        )
        s = tl.dot(q, k).to(tl.bfloat16)
        s = (s.to(tl.float32) * scale).to(tl.bfloat16)
        s = tl.where(n_ok[None, :], s.to(tl.float32), float("-inf"))
        l_i += tl.sum(tl.exp(s - m_i[:, None]), 1)
    # pass 2: normalised probabilities rounded to bf16, then P @ V with fp32 accumulation
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for start in range(0, LK, BLOCK_N):
        offs_n = start + offs_n0
        n_ok = offs_n < LK
        k = tl.load(
            K + pid_b * stride_kb + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=n_ok[None, :],
            other=0.0,
        )
        s = tl.dot(q, k).to(tl.bfloat16)
        s = (s.to(tl.float32) * scale).to(tl.bfloat16)
        s = tl.where(n_ok[None, :], s.to(tl.float32), float("-inf"))
        p = (tl.exp(s - m_i[:, None]) / l_i[:, None]).to(tl.bfloat16)
        v = tl.load(
            V + pid_b * stride_vb + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=n_ok[:, None],
            other=0.0,
        )
        acc = tl.dot(p, v, acc)
    o_ptrs = (
        Out + pid_b * stride_ob + qi[:, None] * stride_om + (head[:, None] * HEAD_DIM + offs_d[None, :]) * stride_od
    )
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=row_ok[:, None])


def mqa_attention_eager_rounding(q, k, v, scale, *, block_m=64, block_n=32, num_warps=4, num_stages=3, out=None):
    """q [B, NH, LQ, D]; k, v [B, 1, LK, D] (one shared K/V head). Returns [B, LQ, NH*D] bf16, the
    layout o_proj consumes. Defaults are tuned on H20 for the pi0.5 prefix and denoise shapes."""
    B, NH, LQ, D = q.shape
    LK = k.shape[2]
    assert k.shape[1] == 1 and v.shape[1] == 1
    if out is None:
        out = torch.empty(B, LQ, NH * D, device=q.device, dtype=q.dtype)
    k3, v3 = k[:, 0], v[:, 0]
    grid = (triton.cdiv(NH * LQ, block_m), B)
    _mqa_eager_rounding[grid](
        q,
        k3,
        v3,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k3.stride(0),
        k3.stride(1),
        k3.stride(2),
        v3.stride(0),
        v3.stride(1),
        v3.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        LQ,
        LK,
        scale,
        NUM_HEADS=NH,
        HEAD_DIM=D,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
    )
    return out
