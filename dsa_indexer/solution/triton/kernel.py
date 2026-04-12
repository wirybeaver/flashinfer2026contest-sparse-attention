"""
DSA TopK Indexer Triton Kernel.

Computes: scores[b, seq_tok] = sum_h( relu(q[b,h,:] @ K[seq_tok,h,:]) * weights[b,h] )
Then selects top-2048 physical token indices per batch element.

Key facts:
- q_index_fp8: [batch, 64, 128] float8_e4m3fn
- k_index_cache_fp8: [num_pages, page_size, 1, 132] int8 (deep_gemm packing)
  Per-page layout (in bytes):
    [FP8 data: page_size * 128 bytes] [Scales: page_size * 4 bytes]
  i.e. token t's FP8 key is at offset t * 128 within the FP8 block,
       token t's float32 scale is at offset t * 4 within the scale block.
- Output physical index = physical_page * page_size + within_page_offset
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_kernel(
    # Query: [batch, NUM_HEADS, HEAD_DIM] stored as raw bytes (float8_e4m3fn)
    q_ptr, q_stride_batch, q_stride_head,
    # K cache: [num_pages, page_size, 1, HEAD_DIM+4] stored as int8
    k_ptr,
    # Weights: [batch, NUM_HEADS] float32
    w_ptr, w_stride_batch,
    # Block table: [batch, max_num_pages] int32
    bt_ptr, bt_stride_batch,
    # Sequence lengths: [batch] int32
    sl_ptr,
    # Output scores: [batch, max_seq_tokens] float32
    scores_ptr, scores_stride_batch,
    # Constants
    NUM_HEADS: tl.constexpr,    # 64
    HEAD_DIM: tl.constexpr,     # 128
    PAGE_SIZE: tl.constexpr,    # 64
):
    """One program per (batch_element, page_in_sequence)."""
    batch_id    = tl.program_id(0)
    page_seq_id = tl.program_id(1)

    seq_len      = tl.load(sl_ptr + batch_id)
    seq_tok_base = page_seq_id * PAGE_SIZE

    # Skip if this page is entirely beyond the sequence
    if seq_tok_base >= seq_len:
        return

    # Physical page index for this (batch, page_in_seq) pair
    phys_page = tl.load(bt_ptr + batch_id * bt_stride_batch + page_seq_id)

    # --- Load Q: [NUM_HEADS, HEAD_DIM] float8 -> float32 ---
    head_range = tl.arange(0, NUM_HEADS)   # [64]
    dim_range  = tl.arange(0, HEAD_DIM)    # [128]

    q_offsets = (batch_id * q_stride_batch
                 + head_range[:, None] * q_stride_head
                 + dim_range[None, :])       # [64, 128]
    # Load raw bytes, bitcast to float8, then promote to float32
    q_raw = tl.load(q_ptr + q_offsets)      # [64, 128] int8
    q_f32 = q_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)  # [64, 128]

    # --- Load weights: [NUM_HEADS] float32 ---
    weights = tl.load(w_ptr + batch_id * w_stride_batch + head_range)  # [64]

    # --- Load K FP8 block for this page: [PAGE_SIZE, HEAD_DIM] ---
    # Page byte base (in int8 elements): phys_page * PAGE_SIZE * (HEAD_DIM + 4)
    page_byte_base = phys_page * PAGE_SIZE * (HEAD_DIM + 4)
    tok_range      = tl.arange(0, PAGE_SIZE)          # [64]

    # Valid token mask
    valid_mask = (seq_tok_base + tok_range) < seq_len  # [PAGE_SIZE]

    # FP8 data: token t at byte offset t * HEAD_DIM within the page FP8 block
    k_fp8_offsets = page_byte_base + tok_range[:, None] * HEAD_DIM + dim_range[None, :]
    k_raw = tl.load(k_ptr + k_fp8_offsets,
                    mask=valid_mask[:, None], other=0)   # [PAGE_SIZE, HEAD_DIM] int8
    k_fp8 = k_raw.to(tl.float8e4nv, bitcast=True)
    k_f32 = k_fp8.to(tl.float32)                        # [PAGE_SIZE, HEAD_DIM]

    # --- Load per-token scales: [PAGE_SIZE] float32 ---
    # Scales start at page_byte_base + PAGE_SIZE * HEAD_DIM (int8 offset)
    # Each scale is 4 bytes (one float32); token t's scale at int8_offset + t*4
    # Cast int8 pointer to float32 pointer for aligned load
    scale_ptr_i8 = k_ptr + (page_byte_base + PAGE_SIZE * HEAD_DIM)
    scale_ptr_f32 = scale_ptr_i8.to(tl.pointer_type(tl.float32))
    scales = tl.load(scale_ptr_f32 + tok_range,
                     mask=valid_mask, other=1.0)          # [PAGE_SIZE]

    # Dequantize: k_dequant[tok, dim] = k_fp8[tok, dim] * scale[tok]
    k_dequant = k_f32 * scales[:, None]                   # [PAGE_SIZE, HEAD_DIM]

    # --- Matrix multiply: QK = Q @ K.T -> [NUM_HEADS, PAGE_SIZE] ---
    # tl.dot(A[M,K], B[K,N]) -> [M,N]
    # Q: [64, 128], K_dequant.T: [128, 64]
    qk = tl.dot(q_f32, tl.trans(k_dequant))              # [NUM_HEADS, PAGE_SIZE]

    # --- ReLU, weight, sum over heads -> [PAGE_SIZE] scores ---
    qk_relu = tl.maximum(qk, 0.0)                        # [NUM_HEADS, PAGE_SIZE]
    tok_scores = tl.sum(qk_relu * weights[:, None], axis=0)  # [PAGE_SIZE]

    # --- Store scores at sequential token positions ---
    score_offsets = batch_id * scores_stride_batch + seq_tok_base + tok_range
    tl.store(scores_ptr + score_offsets, tok_scores, mask=valid_mask)


def kernel(
    q_index_fp8: torch.Tensor,       # [batch, 64, 128] float8_e4m3fn
    k_index_cache_fp8: torch.Tensor, # [num_pages, page_size, 1, 132] int8
    weights: torch.Tensor,           # [batch, 64] float32
    seq_lens: torch.Tensor,          # [batch] int32
    block_table: torch.Tensor,       # [batch, max_num_pages] int32
    topk_indices: torch.Tensor,      # [batch, 2048] int32  (pre-allocated output)
):
    batch_size    = q_index_fp8.shape[0]
    num_heads     = q_index_fp8.shape[1]   # 64
    head_dim      = q_index_fp8.shape[2]   # 128
    page_size     = k_index_cache_fp8.shape[1]  # 64
    max_num_pages = block_table.shape[1]
    topk          = topk_indices.shape[1]  # 2048
    device        = q_index_fp8.device

    topk_indices.fill_(-1)

    max_seq_len = int(seq_lens.max().item()) if batch_size > 0 else 0
    if max_seq_len == 0:
        return

    # Allocate scores [batch, max_num_pages * page_size] initialized to -inf
    max_tokens = max_num_pages * page_size
    scores = torch.full(
        (batch_size, max_tokens),
        fill_value=-1e9,
        dtype=torch.float32,
        device=device,
    )

    # Pass Q as int8 view of the float8_e4m3fn data so Triton can bitcast
    q_i8 = q_index_fp8.view(torch.int8)   # [batch, 64, 128] int8

    # K cache as int8 (already stored as int8)
    k_i8 = k_index_cache_fp8              # [num_pages, page_size, 1, 132] int8
    # Flatten to 1D for raw byte addressing in the kernel
    k_i8_flat = k_i8.reshape(-1)

    grid = (batch_size, max_num_pages)
    _score_kernel[grid](
        q_i8, q_i8.stride(0), q_i8.stride(1),
        k_i8_flat,
        weights, weights.stride(0),
        block_table, block_table.stride(0),
        seq_lens,
        scores, scores.stride(0),
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
    )

    # Top-K selection + physical index mapping (per batch element)
    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())
        if seq_len == 0:
            continue

        actual_k = min(topk, seq_len)

        # Scores at sequential positions 0..seq_len-1
        seq_scores = scores[b, :seq_len]   # [seq_len]

        # Top-k sequential positions
        _, topk_pos = torch.topk(seq_scores, k=actual_k, largest=True, sorted=False)
        # topk_pos: [actual_k] — sequential indices in [0, seq_len)

        # Map sequential index -> physical token index
        #   page_in_seq = topk_pos // page_size
        #   offset_in_page = topk_pos % page_size
        #   phys_page = block_table[b, page_in_seq]
        #   phys_tok = phys_page * page_size + offset_in_page
        page_in_seq    = (topk_pos // page_size).to(torch.long)
        offset_in_page = topk_pos % page_size
        phys_page      = block_table[b, page_in_seq]        # [actual_k] int32
        phys_tok       = phys_page * page_size + offset_in_page.to(torch.int32)

        topk_indices[b, :actual_k] = phys_tok
