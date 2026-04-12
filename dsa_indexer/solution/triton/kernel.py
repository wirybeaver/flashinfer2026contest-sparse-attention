"""
DSA TopK Indexer - Best achievable with exact numerical matching.

The indexer output requires EXACT int32 index matching (zero tolerance).
cuBLAS algorithm selection depends on N (seq_len), so any batching or
parallelization that changes N gives different float32 scores → wrong topk → FAIL.

The ONLY approach that maintains exact numerical correctness:
- Per-batch individual matmuls with N=seq_len (matches reference's cuBLAS calls)
- Selective K gather (only dequantize referenced pages, not all num_pages)
- CPU seq_lens pre-fetch to avoid GPU syncs in loop

This gives ~2x speedup on dequantization + minimal Python overhead.
"""

import torch


def _dequant_selected_pages(k_fp8: torch.Tensor) -> torch.Tensor:
    """[N, ps, 1, 132] int8 → [N, ps, 128] float32."""
    k_u8 = k_fp8.view(torch.uint8)
    N, ps, _, hd_sf = k_u8.shape
    hd   = hd_sf - 4
    flat = k_u8.view(N, ps * hd_sf)
    fp8f = flat[:, :ps * hd].contiguous().view(N, ps, hd).view(torch.float8_e4m3fn).to(torch.float32)
    scl  = flat[:, ps * hd:].contiguous().view(N, ps, 4).view(torch.float32)
    return (fp8f * scl).contiguous()


@torch.no_grad()
def kernel(
    q_index_fp8: torch.Tensor,
    k_index_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
):
    batch_size    = q_index_fp8.shape[0]
    head_dim      = q_index_fp8.shape[2]
    page_size     = k_index_cache_fp8.shape[1]
    max_num_pages = block_table.shape[1]
    topk          = topk_indices.shape[1]
    max_seq       = max_num_pages * page_size

    topk_indices.fill_(-1)
    seq_lens_cpu = seq_lens.tolist()   # One GPU sync for all seq_lens

    q_f32 = q_index_fp8.to(torch.float32)

    # Selective K gather + dequantize (only referenced pages)
    k_sel      = k_index_cache_fp8[block_table.to(torch.long).reshape(-1)]
    K_pages    = _dequant_selected_pages(k_sel)
    K_gathered = K_pages.reshape(batch_size, max_seq, head_dim)

    for b in range(batch_size):
        seq_len = seq_lens_cpu[b]
        if seq_len == 0:
            continue

        # EXACT same computation as reference: N=seq_len per batch element
        K_b  = K_gathered[b, :seq_len]
        q_b  = q_f32[b]
        w_b  = weights[b]

        scores       = q_b @ K_b.T                          # [64, seq_len]
        scores_relu  = torch.relu(scores)
        final_scores = (scores_relu * w_b[:, None]).sum(0)  # [seq_len]

        actual_k = min(topk, seq_len)
        _, topk_pos = torch.topk(final_scores, actual_k)    # sorted=True

        page_in_seq    = (topk_pos // page_size).to(torch.long)
        offset_in_page = topk_pos % page_size
        phys_page      = block_table[b, page_in_seq]
        phys_tok       = phys_page * page_size + offset_in_page.to(torch.int32)
        topk_indices[b, :actual_k] = phys_tok
