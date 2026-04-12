"""
DSA Sparse Attention Triton Kernel.

Flash-attention 2 style over 2048 sparse KV tokens for MLA decode.

Attention formula per head:
  logits[i] = (q_nope @ Kc[i]) + (q_pe @ Kp[i])
  output     = softmax(logits * sm_scale) @ Kc

All 16 heads are processed together in one program (one token per program).

Key shapes:
  q_nope:         [num_tokens, 16, 512]  bfloat16
  q_pe:           [num_tokens, 16,  64]  bfloat16
  ckv_cache:      [num_pages,  64, 512]  bfloat16
  kpe_cache:      [num_pages,  64,  64]  bfloat16
  sparse_indices: [num_tokens, 2048]     int32  (-1 = padding)
  sm_scale:       scalar float32

Outputs (DPS - destination passing style):
  output: [num_tokens, 16, 512] bfloat16
  lse:    [num_tokens, 16]      float32  (2-base log-sum-exp)
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attention_kernel(
    # Queries: [num_tokens, NUM_HEADS, HEAD_CKV/HEAD_KPE] bfloat16
    q_nope_ptr, q_nope_stride_tok, q_nope_stride_head,
    q_pe_ptr,   q_pe_stride_tok,   q_pe_stride_head,
    # KV caches (flattened to [num_pages*PAGE_SIZE, head_dim])
    ckv_ptr, ckv_stride_tok,   # stride = HEAD_CKV
    kpe_ptr, kpe_stride_tok,   # stride = HEAD_KPE
    # Sparse indices: [num_tokens, TOPK] int32
    si_ptr, si_stride_tok,
    # Scalar scale
    sm_scale,
    # Outputs (DPS)
    out_ptr, out_stride_tok, out_stride_head,
    lse_ptr, lse_stride_tok,
    # Runtime shape
    num_tokens,
    # Compile-time constants
    NUM_HEADS_C: tl.constexpr,   # 16
    HEAD_CKV_C:  tl.constexpr,   # 512
    HEAD_KPE_C:  tl.constexpr,   # 64
    TOPK_C:      tl.constexpr,   # 2048
    BLOCK_KV:    tl.constexpr,   # KV tile size (e.g. 64)
):
    """
    One program per token, processes all NUM_HEADS_C heads together.
    Flash-attention 2 online softmax over TOPK_C sparse KV tokens.
    """
    token_id = tl.program_id(0)
    if token_id >= num_tokens:
        return

    # Index ranges
    head_range = tl.arange(0, NUM_HEADS_C)   # [16]
    dim_ckv    = tl.arange(0, HEAD_CKV_C)    # [512]
    dim_kpe    = tl.arange(0, HEAD_KPE_C)    # [64]
    kv_range   = tl.arange(0, BLOCK_KV)      # [BLOCK_KV]

    # --- Load Q for this token: [NUM_HEADS_C, HEAD_*] in float32 ---
    qn_offsets = (token_id * q_nope_stride_tok
                  + head_range[:, None] * q_nope_stride_head
                  + dim_ckv[None, :])                           # [16, 512]
    q_nope = tl.load(q_nope_ptr + qn_offsets).to(tl.float32)  # [16, 512] f32

    qp_offsets = (token_id * q_pe_stride_tok
                  + head_range[:, None] * q_pe_stride_head
                  + dim_kpe[None, :])                           # [16, 64]
    q_pe = tl.load(q_pe_ptr + qp_offsets).to(tl.float32)      # [16, 64] f32

    sm_scale_f = sm_scale.to(tl.float32)

    # --- Online softmax state (per head) ---
    m_i = tl.full([NUM_HEADS_C], value=-1e38, dtype=tl.float32)  # [16] running max
    l_i = tl.zeros([NUM_HEADS_C], dtype=tl.float32)              # [16] running denom
    acc = tl.zeros([NUM_HEADS_C, HEAD_CKV_C], dtype=tl.float32)  # [16, 512] numerator

    si_base = token_id * si_stride_tok

    # --- Iterate over KV tiles ---
    for kv_start in range(0, TOPK_C, BLOCK_KV):
        # Load sparse indices for this tile: [BLOCK_KV] int32
        sparse_idx = tl.load(si_ptr + si_base + kv_start + kv_range)  # [BLOCK_KV]

        # Valid mask: index != -1 and within bounds
        valid = (sparse_idx >= 0) & (kv_start + kv_range < TOPK_C)    # [BLOCK_KV]

        # Clamp invalid indices to 0 (safe load with mask)
        safe_idx = tl.where(valid, sparse_idx, 0).to(tl.int64)

        # --- Gather Kc: [BLOCK_KV, HEAD_CKV_C] from flat ckv ---
        kc_offsets = safe_idx[:, None] * ckv_stride_tok + dim_ckv[None, :]
        kc = tl.load(ckv_ptr + kc_offsets,
                     mask=valid[:, None], other=0.0)             # [BLOCK_KV, 512] bf16
        kc_f32 = kc.to(tl.float32)                              # [BLOCK_KV, 512] f32

        # --- Gather Kp: [BLOCK_KV, HEAD_KPE_C] from flat kpe ---
        kp_offsets = safe_idx[:, None] * kpe_stride_tok + dim_kpe[None, :]
        kp = tl.load(kpe_ptr + kp_offsets,
                     mask=valid[:, None], other=0.0)             # [BLOCK_KV, 64] bf16
        kp_f32 = kp.to(tl.float32)                              # [BLOCK_KV, 64] f32

        # --- Compute logits: [NUM_HEADS_C, BLOCK_KV] ---
        # q_nope [16, 512] @ kc_f32.T [512, BLOCK_KV] -> [16, BLOCK_KV]
        logits = tl.dot(q_nope, tl.trans(kc_f32))
        # q_pe [16, 64] @ kp_f32.T [64, BLOCK_KV] -> [16, BLOCK_KV]
        logits = logits + tl.dot(q_pe, tl.trans(kp_f32))
        logits = logits * sm_scale_f

        # Mask padding
        logits = tl.where(valid[None, :], logits, -1e38)

        # --- Flash-attention 2 online softmax update ---
        m_ij = tl.max(logits, axis=1)                           # [16] tile max
        # Unnormalized attention weights within tile (relative to tile max)
        p = tl.exp(logits - m_ij[:, None])                      # [16, BLOCK_KV]

        m_new  = tl.maximum(m_i, m_ij)                          # [16]
        alpha  = tl.exp(m_i  - m_new)                           # [16] old correction
        beta   = tl.exp(m_ij - m_new)                           # [16] tile correction

        l_tile = tl.sum(p, axis=1)                               # [16]
        l_i    = alpha * l_i + beta * l_tile                    # [16]

        # acc = alpha * acc + beta * (p @ Kc)
        # p: [16, BLOCK_KV] f32, kc_f32: [BLOCK_KV, 512] f32 -> [16, 512]
        p_v = tl.dot(p, kc_f32)                                  # [16, 512]
        acc  = alpha[:, None] * acc + beta[:, None] * p_v        # [16, 512]

        m_i = m_new

    # --- Normalize ---
    # Avoid division by zero for tokens where all KV are masked (l_i == 0)
    l_i_safe = tl.maximum(l_i, 1e-9)
    out_f32  = acc / l_i_safe[:, None]                           # [16, 512]

    # --- 2-base LSE: (m_i + ln(l_i)) / ln(2) ---
    lse = (m_i + tl.log(l_i_safe)) * 1.4426950408889634         # = 1/ln(2)

    # --- Store output ---
    out_base    = token_id * out_stride_tok
    out_offsets = out_base + head_range[:, None] * out_stride_head + dim_ckv[None, :]
    tl.store(out_ptr + out_offsets, out_f32.to(tl.bfloat16))

    # --- Store LSE ---
    lse_offsets = token_id * lse_stride_tok + head_range
    tl.store(lse_ptr + lse_offsets, lse)


def kernel(
    q_nope: torch.Tensor,          # [num_tokens, 16, 512] bfloat16
    q_pe: torch.Tensor,            # [num_tokens, 16, 64] bfloat16
    ckv_cache: torch.Tensor,       # [num_pages, 64, 512] bfloat16
    kpe_cache: torch.Tensor,       # [num_pages, 64, 64] bfloat16
    sparse_indices: torch.Tensor,  # [num_tokens, 2048] int32
    sm_scale: torch.Tensor,        # scalar float32
    output: torch.Tensor,          # [num_tokens, 16, 512] bfloat16 (pre-allocated)
    lse: torch.Tensor,             # [num_tokens, 16] float32 (pre-allocated)
):
    num_tokens = q_nope.shape[0]
    num_heads  = q_nope.shape[1]   # 16
    head_ckv   = q_nope.shape[2]   # 512
    head_kpe   = q_pe.shape[2]     # 64
    topk       = sparse_indices.shape[1]  # 2048

    if num_tokens == 0:
        return

    # Flatten KV caches to [num_pages * page_size, head_dim]
    # Allows flat indexing: ckv_flat[flat_idx] = ckv_cache[flat_idx // page_size, flat_idx % page_size, :]
    ckv_flat = ckv_cache.reshape(-1, head_ckv)   # [total_kv_tokens, 512]
    kpe_flat = kpe_cache.reshape(-1, head_kpe)   # [total_kv_tokens, 64]

    BLOCK_KV = 64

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
    )
