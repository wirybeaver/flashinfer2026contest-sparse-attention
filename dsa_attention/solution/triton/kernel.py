"""
DSA Sparse Attention Triton Kernel - Split-KV for B200 SM utilization.

Problem: single-pass kernel has only 1-8 programs (1 per token) on 132 SMs → 6% utilization.

Solution: Split-KV parallel attention
- Scatter pass: Grid=[num_tokens, N_PAR] processes N_PAR KV chunks in parallel
- Merge pass: Grid=[num_tokens, num_heads] merges N_PAR partial softmax results
- With N_PAR=16 and num_tokens=8: 128 scatter + 128 merge = 256 programs → 97% SM utilization

Each scatter program processes BLOCK_KV=128 KV entries for ALL 16 heads:
- Kc tile: 128×512 bf16 = 128KB (fits in 256KB SRAM)
- Uses bfloat16 tl.dot → Blackwell tensor cores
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
    # Partial outputs [num_tokens, N_PAR, num_heads, head_ckv] f32
    pacc_ptr, pm_ptr, pl_ptr,
    pacc_stride_tok, pacc_stride_par,   # pacc_stride_head = HEAD_CKV_C
    pm_stride_tok,   pm_stride_par,     # pm stride over heads = 1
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

    # Load Q for all heads: [16, 512] and [16, 64] bf16
    qn_offsets = token_id * q_nope_stride_tok + head_range[:, None] * q_nope_stride_head + dim_ckv[None, :]
    q_nope = tl.load(q_nope_ptr + qn_offsets)        # [16, 512] bf16

    qp_offsets = token_id * q_pe_stride_tok + head_range[:, None] * q_pe_stride_head + dim_kpe[None, :]
    q_pe = tl.load(q_pe_ptr + qp_offsets)             # [16, 64] bf16

    sm_scale_f = sm_scale.to(tl.float32)

    # KV chunk for this program
    kv_start   = par_id * BLOCK_KV
    si_offsets = token_id * si_stride_tok + kv_start + kv_range
    sparse_idx = tl.load(si_ptr + si_offsets)          # [BLOCK_KV] int32

    valid    = (sparse_idx >= 0) & (kv_range < TOPK_C)
    safe_idx = tl.where(valid, sparse_idx, 0).to(tl.int64)

    kc_offsets = safe_idx[:, None] * ckv_stride_tok + dim_ckv[None, :]
    kc = tl.load(ckv_ptr + kc_offsets, mask=valid[:, None], other=0.0)   # [BLOCK_KV, 512] bf16

    kp_offsets = safe_idx[:, None] * kpe_stride_tok + dim_kpe[None, :]
    kp = tl.load(kpe_ptr + kp_offsets, mask=valid[:, None], other=0.0)   # [BLOCK_KV, 64] bf16

    # Logits: [16, BLOCK_KV] using bf16 tensor cores
    logits = tl.dot(q_nope, tl.trans(kc)) + tl.dot(q_pe, tl.trans(kp))
    logits  = logits * sm_scale_f
    logits  = tl.where(valid[None, :], logits, -1e38)

    # Partial online softmax for this chunk
    m_ij = tl.max(logits, axis=1)                     # [16]
    p    = tl.exp(logits - m_ij[:, None])              # [16, BLOCK_KV]
    l_ij = tl.sum(p, axis=1)                           # [16]
    acc  = tl.dot(p.to(kc.dtype), kc)                 # [16, 512] f32 (bf16 TC)

    # Store partial results
    # pacc[token_id, par_id, head, dim] = acc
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
    """One program per (token, head). Merges N_PAR partial softmax states."""
    token_id = tl.program_id(0)
    head_id  = tl.program_id(1)
    if token_id >= num_tokens:
        return

    dim_ckv   = tl.arange(0, HEAD_CKV_C)
    par_range = tl.arange(0, N_PAR)

    # Load all partial m and l: [N_PAR]
    pm_base    = token_id * pm_stride_tok + head_id
    pm_offsets = pm_base + par_range * pm_stride_par
    m_parts    = tl.load(pm_ptr + pm_offsets)  # [N_PAR]
    l_parts    = tl.load(pl_ptr + pm_offsets)  # [N_PAR] (pl shares layout with pm)

    # Compute global max and sum
    m_global = tl.max(m_parts)
    alpha    = tl.exp(m_parts - m_global)       # [N_PAR]
    l_global = tl.sum(alpha * l_parts)

    # Merge acc using a loop (avoids subscripting alpha[i])
    # Instead, reload m_i per chunk from global memory to compute per-chunk scale
    merged_acc = tl.zeros([HEAD_CKV_C], dtype=tl.float32)
    for i in range(N_PAR):
        # Load m_i and l_i from global memory for chunk i
        pm_offset_i = token_id * pm_stride_tok + i * pm_stride_par + head_id
        m_i = tl.load(pm_ptr + pm_offset_i)    # scalar
        ai  = tl.exp(m_i - m_global)           # scalar weight

        # Load partial acc for (token, chunk_i, head)
        pacc_base = (token_id * pacc_stride_tok
                     + i * pacc_stride_par
                     + head_id * HEAD_CKV_C)
        acc_i = tl.load(pacc_ptr + pacc_base + dim_ckv)  # [HEAD_CKV_C]
        merged_acc = merged_acc + (ai / tl.maximum(l_global, 1e-9)) * acc_i

    out_base = token_id * out_stride_tok + head_id * out_stride_head
    tl.store(out_ptr + out_base + dim_ckv, merged_acc.to(tl.bfloat16))

    l_safe = tl.maximum(l_global, 1e-9)
    lse    = (m_global + tl.log(l_safe)) * 1.4426950408889634
    tl.store(lse_ptr + token_id * lse_stride_tok + head_id, lse)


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
    num_heads  = q_nope.shape[1]   # 16
    head_ckv   = q_nope.shape[2]   # 512
    head_kpe   = q_pe.shape[2]     # 64
    topk       = sparse_indices.shape[1]  # 2048

    if num_tokens == 0:
        return

    ckv_flat = ckv_cache.reshape(-1, head_ckv)
    kpe_flat = kpe_cache.reshape(-1, head_kpe)

    BLOCK_KV = 64   # KV entries per parallel chunk — sweet spot
    N_PAR    = topk // BLOCK_KV  # 2048 / 64 = 32 chunks
    device   = q_nope.device

    # Partial result buffers
    # pacc: [num_tokens, N_PAR, num_heads, head_ckv] f32
    pacc = torch.empty(num_tokens, N_PAR, num_heads, head_ckv,
                       dtype=torch.float32, device=device)
    # pm, pl: [num_tokens, N_PAR, num_heads] f32 (stored flat per head)
    pm   = torch.empty(num_tokens, N_PAR, num_heads,
                       dtype=torch.float32, device=device)
    pl   = torch.empty(num_tokens, N_PAR, num_heads,
                       dtype=torch.float32, device=device)

    # Pass 1: Scatter - compute partial softmax per KV chunk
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
        num_warps=8,
        num_stages=2,
    )

    # Pass 2: Merge - combine partial softmax states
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
