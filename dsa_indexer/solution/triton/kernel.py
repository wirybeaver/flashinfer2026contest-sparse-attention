"""
DSA TopK Indexer - Optimized loop-based implementation.

Correctness: per-batch individual torch.matmul (numerically identical to reference).
Speed:
1. Gather only block_table-referenced pages (not all num_pages)
2. Pre-move seq_lens to CPU list to avoid 31 GPU syncs in loop
3. Pre-slice K (vectorized gather avoids loop-internal slicing)
"""

import torch


def _dequant_selected_pages(k_fp8: torch.Tensor) -> torch.Tensor:
    """[N, ps, 1, 132] int8 → [N, ps, 128] float32 (matches reference dequant)."""
    k_u8 = k_fp8.view(torch.uint8)
    N, ps, _, hd_sf = k_u8.shape
    hd    = hd_sf - 4
    flat  = k_u8.view(N, ps * hd_sf)
    fp8_f = flat[:, :ps * hd].contiguous().view(N, ps, hd).view(torch.float8_e4m3fn).to(torch.float32)
    scale = flat[:, ps * hd:].contiguous().view(N, ps, 4).view(torch.float32)  # [N, ps, 1]
    return (fp8_f * scale).contiguous()  # [N, ps, hd]


@torch.no_grad()
def kernel(
    q_index_fp8: torch.Tensor,       # [batch, 64, 128] float8_e4m3fn
    k_index_cache_fp8: torch.Tensor, # [num_pages, page_size, 1, 132] int8
    weights: torch.Tensor,           # [batch, 64] float32
    seq_lens: torch.Tensor,          # [batch] int32
    block_table: torch.Tensor,       # [batch, max_num_pages] int32
    topk_indices: torch.Tensor,      # [batch, 2048] int32 (pre-allocated output)
):
    batch_size    = q_index_fp8.shape[0]
    head_dim      = q_index_fp8.shape[2]   # 128
    page_size     = k_index_cache_fp8.shape[1]  # 64
    max_num_pages = block_table.shape[1]
    topk          = topk_indices.shape[1]  # 2048
    max_seq       = max_num_pages * page_size

    topk_indices.fill_(-1)

    # ── Move seq_lens to CPU once (avoids 31 GPU syncs in the loop) ──
    seq_lens_cpu = seq_lens.tolist()   # single GPU→CPU copy, returns list of Python ints

    # ── Q: float8 → float32 ──
    q_f32 = q_index_fp8.to(torch.float32)  # [batch, 64, 128]

    # ── Selective gather + dequantize ──
    # Only dequantize pages actually referenced, not all num_pages
    page_idx_flat = block_table.to(torch.long).reshape(-1)      # [batch * max_num_pages]
    k_sel         = k_index_cache_fp8[page_idx_flat]            # [batch*max_pages, ps, 1, 132]
    K_pages       = _dequant_selected_pages(k_sel)              # [batch*max_pages, ps, hd]
    K_gathered    = K_pages.reshape(batch_size, max_seq, head_dim)  # [batch, max_seq, hd]

    # ── Per-batch individual matmul (numerically identical to reference) ──
    for b in range(batch_size):
        seq_len = seq_lens_cpu[b]   # CPU list access, no GPU sync!
        if seq_len == 0:
            continue

        K_b  = K_gathered[b, :seq_len]      # [seq_len, head_dim] (view, no copy)
        q_b  = q_f32[b]                     # [64, head_dim]
        w_b  = weights[b]                   # [64]

        # Exact reference computation
        scores       = q_b @ K_b.T                             # [64, seq_len]
        scores_relu  = torch.relu(scores)
        final_scores = (scores_relu * w_b[:, None]).sum(0)     # [seq_len]

        actual_k = min(topk, seq_len)
        _, topk_pos = torch.topk(final_scores, actual_k)       # sorted=True (default)

        page_in_seq    = (topk_pos // page_size).to(torch.long)
        offset_in_page = topk_pos % page_size
        phys_page      = block_table[b, page_in_seq]
        phys_tok       = phys_page * page_size + offset_in_page.to(torch.int32)
        topk_indices[b, :actual_k] = phys_tok
