"""
DSA Sparse Attention Triton Kernel - Optimized for B200 Tensor Cores.

Key changes from initial version:
1. Use bfloat16 inputs for tl.dot → Blackwell TC throughput (~9x vs FP32 CUDA cores)
2. Tune BLOCK_KV for better SM coverage and register usage
3. Accumulate in float32 for precision
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention_kernel(
    # Queries: [num_tokens, NUM_HEADS, HEAD_CKV/KPE] bfloat16
    q_nope_ptr, q_nope_stride_tok, q_nope_stride_head,
    q_pe_ptr,   q_pe_stride_tok,   q_pe_stride_head,
    # KV caches (flat)
    ckv_ptr, ckv_stride_tok,
    kpe_ptr, kpe_stride_tok,
    # Sparse indices
    si_ptr, si_stride_tok,
    sm_scale,
    # Outputs
    out_ptr, out_stride_tok, out_stride_head,
    lse_ptr, lse_stride_tok,
    num_tokens,
    # Compile-time
    NUM_HEADS_C: tl.constexpr,
    HEAD_CKV_C:  tl.constexpr,
    HEAD_KPE_C:  tl.constexpr,
    TOPK_C:      tl.constexpr,
    BLOCK_KV:    tl.constexpr,
):
    token_id = tl.program_id(0)
    if token_id >= num_tokens:
        return

    head_range = tl.arange(0, NUM_HEADS_C)
    dim_ckv    = tl.arange(0, HEAD_CKV_C)
    dim_kpe    = tl.arange(0, HEAD_KPE_C)
    kv_range   = tl.arange(0, BLOCK_KV)

    # Load Q in bfloat16 (for TC)
    qn_offsets = (token_id * q_nope_stride_tok
                  + head_range[:, None] * q_nope_stride_head
                  + dim_ckv[None, :])
    q_nope = tl.load(q_nope_ptr + qn_offsets)   # [16, 512] bf16

    qp_offsets = (token_id * q_pe_stride_tok
                  + head_range[:, None] * q_pe_stride_head
                  + dim_kpe[None, :])
    q_pe = tl.load(q_pe_ptr + qp_offsets)        # [16, 64] bf16

    sm_scale_f = sm_scale.to(tl.float32)

    m_i = tl.full([NUM_HEADS_C], value=-1e38, dtype=tl.float32)
    l_i = tl.zeros([NUM_HEADS_C], dtype=tl.float32)
    acc = tl.zeros([NUM_HEADS_C, HEAD_CKV_C], dtype=tl.float32)

    si_base = token_id * si_stride_tok

    for kv_start in range(0, TOPK_C, BLOCK_KV):
        sparse_idx = tl.load(si_ptr + si_base + kv_start + kv_range)
        valid = (sparse_idx >= 0) & (kv_start + kv_range < TOPK_C)
        safe_idx = tl.where(valid, sparse_idx, 0).to(tl.int64)

        # Gather Kc [BLOCK_KV, 512] bf16
        kc_offsets = safe_idx[:, None] * ckv_stride_tok + dim_ckv[None, :]
        kc = tl.load(ckv_ptr + kc_offsets, mask=valid[:, None], other=0.0)  # bf16

        # Gather Kp [BLOCK_KV, 64] bf16
        kp_offsets = safe_idx[:, None] * kpe_stride_tok + dim_kpe[None, :]
        kp = tl.load(kpe_ptr + kp_offsets, mask=valid[:, None], other=0.0)  # bf16

        # Logits using bf16 → tensor cores! [16, BLOCK_KV] f32 acc
        logits = tl.dot(q_nope, tl.trans(kc))
        logits = logits + tl.dot(q_pe, tl.trans(kp))
        logits = logits * sm_scale_f
        logits = tl.where(valid[None, :], logits, -1e38)

        # Online softmax
        m_ij = tl.max(logits, axis=1)
        p    = tl.exp(logits - m_ij[:, None])

        m_new  = tl.maximum(m_i, m_ij)
        alpha  = tl.exp(m_i   - m_new)
        beta   = tl.exp(m_ij  - m_new)
        l_tile = tl.sum(p, axis=1)
        l_i    = alpha * l_i + beta * l_tile
        m_i    = m_new

        # Output accumulation: p @ Kc using bf16 → tensor cores!
        p_v = tl.dot(p.to(kc.dtype), kc)         # [16, BLOCK_KV] bf16 × [BLOCK_KV, 512] bf16
        acc = alpha[:, None] * acc + beta[:, None] * p_v

    l_safe   = tl.maximum(l_i, 1e-9)
    out_f32  = acc / l_safe[:, None]
    lse      = (m_i + tl.log(l_safe)) * 1.4426950408889634

    out_base    = token_id * out_stride_tok
    out_offsets = out_base + head_range[:, None] * out_stride_head + dim_ckv[None, :]
    tl.store(out_ptr + out_offsets, out_f32.to(tl.bfloat16))

    lse_offsets = token_id * lse_stride_tok + head_range
    tl.store(lse_ptr + lse_offsets, lse)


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

    BLOCK_KV = 128   # Larger tile → fewer iterations, better TC utilization

    grid = (num_tokens,)
    _attention_kernel[grid](
        q_nope, q_nope.stride(0), q_nope.stride(1),
        q_pe,   q_pe.stride(0),   q_pe.stride(1),
        ckv_flat, ckv_flat.stride(0),
        kpe_flat, kpe_flat.stride(0),
        sparse_indices, sparse_indices.stride(0),
        sm_scale,
        output, output.stride(0), output.stride(1),
        lse, lse.stride(0),
        num_tokens,
        NUM_HEADS_C=num_heads,
        HEAD_CKV_C=head_ckv,
        HEAD_KPE_C=head_kpe,
        TOPK_C=topk,
        BLOCK_KV=BLOCK_KV,
        num_warps=8,
        num_stages=2,  # Software pipelining: prefetch next KV while computing current
    )
