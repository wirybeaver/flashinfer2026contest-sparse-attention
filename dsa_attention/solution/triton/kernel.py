"""
DSA Sparse Attention Triton Kernel - Best known configuration.

Two-pass split-KV: BLOCK_KV=64, N_PAR=32
- Scatter: Grid=[num_tokens, 32] with num_warps=8, num_stages=2
- Merge: Grid=[num_tokens, 16] with loop-based accumulation

Trying num_warps=16 for scatter to improve latency hiding for KV gathers.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_kernel(
    q_nope_ptr, q_nope_stride_tok, q_nope_stride_head,
    q_pe_ptr,   q_pe_stride_tok,   q_pe_stride_head,
    ckv_ptr, ckv_stride_tok,
    kpe_ptr, kpe_stride_tok,
    si_ptr, si_stride_tok,
    sm_scale,
    pacc_ptr, pm_ptr, pl_ptr,
    pacc_stride_tok, pacc_stride_par,
    pm_stride_tok,   pm_stride_par,
    num_tokens,
    NUM_HEADS_C: tl.constexpr,
    HEAD_CKV_C:  tl.constexpr,
    HEAD_KPE_C:  tl.constexpr,
    BLOCK_KV:    tl.constexpr,
    TOPK_C:      tl.constexpr,
):
    token_id = tl.program_id(0)
    par_id   = tl.program_id(1)
    if token_id >= num_tokens:
        return

    head_range = tl.arange(0, NUM_HEADS_C)
    dim_ckv    = tl.arange(0, HEAD_CKV_C)
    dim_kpe    = tl.arange(0, HEAD_KPE_C)
    kv_range   = tl.arange(0, BLOCK_KV)

    q_nope = tl.load(q_nope_ptr + token_id * q_nope_stride_tok
                     + head_range[:, None] * q_nope_stride_head + dim_ckv[None, :])
    q_pe   = tl.load(q_pe_ptr + token_id * q_pe_stride_tok
                     + head_range[:, None] * q_pe_stride_head + dim_kpe[None, :])
    sm_scale_f = sm_scale.to(tl.float32)

    kv_start   = par_id * BLOCK_KV
    sparse_idx = tl.load(si_ptr + token_id * si_stride_tok + kv_start + kv_range)
    valid      = (sparse_idx >= 0) & (kv_range < TOPK_C)
    safe_idx   = tl.where(valid, sparse_idx, 0).to(tl.int64)

    kc = tl.load(ckv_ptr + safe_idx[:, None] * ckv_stride_tok + dim_ckv[None, :],
                 mask=valid[:, None], other=0.0)
    kp = tl.load(kpe_ptr + safe_idx[:, None] * kpe_stride_tok + dim_kpe[None, :],
                 mask=valid[:, None], other=0.0)

    logits = tl.dot(q_nope, tl.trans(kc)) + tl.dot(q_pe, tl.trans(kp))
    logits  = logits * sm_scale_f
    logits  = tl.where(valid[None, :], logits, -1e38)

    m_ij = tl.max(logits, axis=1)
    p    = tl.exp(logits - m_ij[:, None])
    l_ij = tl.sum(p, axis=1)
    acc  = tl.dot(p.to(kc.dtype), kc)

    pacc_base    = token_id * pacc_stride_tok + par_id * pacc_stride_par
    pacc_offsets = pacc_base + head_range[:, None] * HEAD_CKV_C + dim_ckv[None, :]
    tl.store(pacc_ptr + pacc_offsets, acc)

    pm_base = token_id * pm_stride_tok + par_id * pm_stride_par
    tl.store(pm_ptr + pm_base + head_range, m_ij)
    tl.store(pl_ptr + pm_base + head_range, l_ij)


@triton.jit
def _merge_kernel(
    pacc_ptr, pm_ptr, pl_ptr,
    pacc_stride_tok, pacc_stride_par,
    pm_stride_tok,   pm_stride_par,
    out_ptr, out_stride_tok, out_stride_head,
    lse_ptr, lse_stride_tok,
    num_tokens,
    N_PAR:       tl.constexpr,
    NUM_HEADS_C: tl.constexpr,
    HEAD_CKV_C:  tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id  = tl.program_id(1)
    if token_id >= num_tokens:
        return

    dim_ckv   = tl.arange(0, HEAD_CKV_C)
    par_range = tl.arange(0, N_PAR)

    pm_base = token_id * pm_stride_tok + head_id
    m_parts = tl.load(pm_ptr + pm_base + par_range * pm_stride_par)
    l_parts = tl.load(pl_ptr + pm_base + par_range * pm_stride_par)

    m_global = tl.max(m_parts)
    alpha    = tl.exp(m_parts - m_global)
    l_global = tl.sum(alpha * l_parts)

    merged_acc = tl.zeros([HEAD_CKV_C], dtype=tl.float32)
    for i in range(N_PAR):
        pm_offset_i = token_id * pm_stride_tok + i * pm_stride_par + head_id
        m_i = tl.load(pm_ptr + pm_offset_i)
        ai  = tl.exp(m_i - m_global)
        pacc_base = (token_id * pacc_stride_tok + i * pacc_stride_par
                     + head_id * HEAD_CKV_C)
        acc_i = tl.load(pacc_ptr + pacc_base + dim_ckv)
        merged_acc = merged_acc + (ai / tl.maximum(l_global, 1e-9)) * acc_i

    out_base = token_id * out_stride_tok + head_id * out_stride_head
    tl.store(out_ptr + out_base + dim_ckv, merged_acc.to(tl.bfloat16))

    l_safe = tl.maximum(l_global, 1e-9)
    lse    = (m_global + tl.log(l_safe)) * 1.4426950408889634
    tl.store(lse_ptr + token_id * lse_stride_tok + head_id, lse)


_BUF_CACHE = {}


def _get_workspace(num_tokens, n_par, num_heads, head_ckv, device):
    """Module-level workspace cache to avoid per-call torch.empty overhead."""
    key = (num_tokens, n_par, num_heads, head_ckv, str(device))
    buf = _BUF_CACHE.get(key)
    if buf is None:
        # Single contiguous buffer for pacc + pm + pl
        pacc_size = num_tokens * n_par * num_heads * head_ckv
        m_size = num_tokens * n_par * num_heads
        total = pacc_size + 2 * m_size
        buf_storage = torch.empty(total, dtype=torch.float32, device=device)
        pacc = buf_storage[:pacc_size].view(num_tokens, n_par, num_heads, head_ckv)
        pm = buf_storage[pacc_size:pacc_size + m_size].view(num_tokens, n_par, num_heads)
        pl = buf_storage[pacc_size + m_size:].view(num_tokens, n_par, num_heads)
        buf = (pacc, pm, pl)
        _BUF_CACHE[key] = buf
    return buf


def kernel(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    sparse_indices: torch.Tensor,
    sm_scale: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
):
    num_tokens = q_nope.shape[0]
    num_heads  = q_nope.shape[1]
    head_ckv   = q_nope.shape[2]
    head_kpe   = q_pe.shape[2]
    topk       = sparse_indices.shape[1]

    if num_tokens == 0:
        return

    ckv_flat = ckv_cache.reshape(-1, head_ckv)
    kpe_flat = kpe_cache.reshape(-1, head_kpe)

    BLOCK_KV = 64
    N_PAR    = topk // BLOCK_KV   # 32

    device = q_nope.device
    pacc, pm, pl = _get_workspace(num_tokens, N_PAR, num_heads, head_ckv, device)

    _scatter_kernel[(num_tokens, N_PAR)](
        q_nope, q_nope.stride(0), q_nope.stride(1),
        q_pe,   q_pe.stride(0),   q_pe.stride(1),
        ckv_flat, ckv_flat.stride(0),
        kpe_flat, kpe_flat.stride(0),
        sparse_indices, sparse_indices.stride(0),
        sm_scale,
        pacc, pm, pl,
        pacc.stride(0), pacc.stride(1),
        pm.stride(0),   pm.stride(1),
        num_tokens,
        NUM_HEADS_C=num_heads,
        HEAD_CKV_C=head_ckv,
        HEAD_KPE_C=head_kpe,
        BLOCK_KV=BLOCK_KV,
        TOPK_C=topk,
        num_warps=4,    # Try fewer warps per block, more blocks per SM
        num_stages=2,
    )

    _merge_kernel[(num_tokens, num_heads)](
        pacc, pm, pl,
        pacc.stride(0), pacc.stride(1),
        pm.stride(0),   pm.stride(1),
        output, output.stride(0), output.stride(1),
        lse,   lse.stride(0),
        num_tokens,
        N_PAR=N_PAR,
        NUM_HEADS_C=num_heads,
        HEAD_CKV_C=head_ckv,
        num_warps=4,
    )
