"""
DSA TopK Indexer - Optimized vectorized implementation.

Key optimization: only dequantize pages referenced in block_table, not all pages.
- Before: dequantize all num_pages (up to 11923 pages = ~390MB)
- After: dequantize only batch*max_num_pages (up to 2821 pages = ~91MB)
- For batch=1, max_pages=1: 12500x less work on dequantization!

Correctness: still uses individual per-batch torch.matmul to maintain
bit-exact numerical equivalence with the reference implementation.
"""

import torch


def _dequant_selected_pages(
    k_fp8: torch.Tensor,   # [N, page_size, 1, 132] int8 (only selected pages)
) -> torch.Tensor:
    """Dequantize N selected pages → [N, page_size, 128] float32."""
    k_u8 = k_fp8.view(torch.uint8)
    N, page_size, _, head_dim_sf = k_u8.shape
    head_dim = head_dim_sf - 4  # 128

    kv_flat     = k_u8.view(N, page_size * head_dim_sf)
    fp8_bytes   = kv_flat[:, :page_size * head_dim].contiguous()
    fp8_float   = fp8_bytes.view(N, page_size, head_dim).view(torch.float8_e4m3fn).to(torch.float32)
    scale_bytes = kv_flat[:, page_size * head_dim:].contiguous()
    scale       = scale_bytes.view(N, page_size, 4).view(torch.float32)  # [N, page_size, 1]
    return (fp8_float * scale).contiguous()  # [N, page_size, head_dim]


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

    topk_indices.fill_(-1)

    # Pre-process Q: float8_e4m3fn → float32
    q_f32 = q_index_fp8.to(torch.float32)   # [batch, 64, 128]

    # ── Gather ONLY the pages referenced in block_table ──
    # Instead of dequantizing all num_pages, only dequantize the pages we need.
    # block_table: [batch, max_num_pages] int32
    page_idx_flat = block_table.to(torch.long).reshape(-1)      # [batch * max_num_pages]
    k_selected    = k_index_cache_fp8[page_idx_flat]            # [batch*max_pages, ps, 1, 132]
    K_pages       = _dequant_selected_pages(k_selected)         # [batch*max_pages, ps, hd]

    # Reshape to [batch, max_num_pages * page_size, head_dim]
    max_seq   = max_num_pages * page_size
    K_gathered = K_pages.reshape(batch_size, max_seq, head_dim)  # [batch, max_seq, hd]

    # ── Per-batch individual matmul (numerically identical to reference) ──
    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())
        if seq_len == 0:
            continue

        K_b  = K_gathered[b, :seq_len]     # [seq_len, head_dim]
        q_b  = q_f32[b]                    # [64, head_dim]
        w_b  = weights[b]                  # [64]

        # Matches reference exactly
        scores       = q_b @ K_b.T
        scores_relu  = torch.relu(scores)
        final_scores = (scores_relu * w_b[:, None]).sum(0)  # [seq_len]

        actual_k = min(topk, seq_len)
        _, topk_pos = torch.topk(final_scores, actual_k)   # sorted=True (default)

        page_in_seq    = (topk_pos // page_size).to(torch.long)
        offset_in_page = topk_pos % page_size
        phys_page      = block_table[b, page_in_seq]
        phys_tok       = phys_page * page_size + offset_in_page.to(torch.int32)

        topk_indices[b, :actual_k] = phys_tok
