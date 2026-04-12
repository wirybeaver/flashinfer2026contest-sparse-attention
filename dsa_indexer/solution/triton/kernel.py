"""
DSA TopK Indexer - Mirrors the definition reference implementation exactly.

Uses vectorized PyTorch with sorted=True topk for deterministic output.
This will be used as the correctness baseline before optimizing with Triton.
"""

import torch


def _dequant_fp8_kv_cache(k_index_cache_fp8: torch.Tensor) -> torch.Tensor:
    """
    Dequantize k_index_cache_fp8 from deep_gemm format.

    Input: [num_pages, page_size, 1, 132] int8 (viewed as uint8)
    Per-page memory: [FP8 data: page_size*128 bytes][Scale: page_size*4 bytes]

    Output: [num_pages, page_size, 128] float32
    """
    k = k_index_cache_fp8.view(torch.uint8)
    num_pages, page_size, num_heads, head_dim_sf = k.shape
    head_dim = head_dim_sf - 4  # 128

    # Flat per-page view: [num_pages, page_size * 132]
    kv_flat = k.view(num_pages, page_size * head_dim_sf)

    # FP8 block: first page_size * head_dim bytes
    fp8_bytes  = kv_flat[:, :page_size * head_dim].contiguous()
    fp8_tensor = fp8_bytes.view(num_pages, page_size, head_dim).view(torch.float8_e4m3fn)
    fp8_float  = fp8_tensor.to(torch.float32)  # [num_pages, page_size, head_dim]

    # Scale block: last page_size * 4 bytes → [num_pages, page_size, 1] float32
    scale_bytes = kv_flat[:, page_size * head_dim:].contiguous()
    scale       = scale_bytes.view(num_pages, page_size, 4).view(torch.float32)

    return fp8_float * scale  # [num_pages, page_size, head_dim]


@torch.no_grad()
def kernel(
    q_index_fp8: torch.Tensor,       # [batch, 64, 128] float8_e4m3fn
    k_index_cache_fp8: torch.Tensor, # [num_pages, page_size, 1, 132] int8
    weights: torch.Tensor,           # [batch, 64] float32
    seq_lens: torch.Tensor,          # [batch] int32
    block_table: torch.Tensor,       # [batch, max_num_pages] int32
    topk_indices: torch.Tensor,      # [batch, 2048] int32 (pre-allocated output)
):
    batch_size, num_index_heads, index_head_dim = q_index_fp8.shape
    num_pages, page_size, _, _ = k_index_cache_fp8.shape
    topk = topk_indices.shape[1]  # 2048

    device = q_index_fp8.device

    # Dequantize inputs (matches reference exactly)
    q = q_index_fp8.to(torch.float32)         # [batch, heads, head_dim]
    K_all = _dequant_fp8_kv_cache(k_index_cache_fp8)  # [num_pages, page_size, head_dim]

    topk_indices.fill_(-1)

    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())
        if seq_len == 0:
            continue

        num_pages_for_seq = (seq_len + page_size - 1) // page_size
        page_indices = block_table[b, :num_pages_for_seq].to(torch.long)

        K_paged = K_all[page_indices]                              # [num_pages_for_seq, page_size, head_dim]
        K       = K_paged.reshape(-1, index_head_dim)[:seq_len]   # [seq_len, head_dim]

        q_b = q[b]      # [num_heads, head_dim]
        w   = weights[b]  # [num_heads]

        scores         = q_b @ K.T                          # [num_heads, seq_len]
        scores_relu    = torch.relu(scores)                 # [num_heads, seq_len]
        weighted_scores = scores_relu * w[:, None]          # [num_heads, seq_len]
        final_scores   = weighted_scores.sum(dim=0)         # [seq_len]

        actual_topk = min(topk, seq_len)
        _, topk_idx = torch.topk(final_scores, actual_topk)  # sorted=True (default)

        page_idx_per_token = topk_idx // page_size
        offset_per_token   = topk_idx % page_size
        global_page_idx    = page_indices[page_idx_per_token]
        topk_tokens        = global_page_idx * page_size + offset_per_token

        topk_indices[b, :actual_topk] = topk_tokens.to(torch.int32)
