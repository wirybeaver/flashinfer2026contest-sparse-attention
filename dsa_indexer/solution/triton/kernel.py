"""
DSA TopK Indexer - Fused Triton dequant + adaptive CUDA stream parallelism.

- Triton kernel for fused page-gather + FP8 dequant (single kernel launch)
- CUDA streams for overlapping per-batch ops on large workloads
- Per-batch cuBLAS matmul + exact reference ops for correctness
"""
import torch
import triton
import triton.language as tl

_streams = []


def _get_streams(n, device):
    global _streams
    if len(_streams) < n:
        _streams = [torch.cuda.Stream(device=device) for _ in range(n)]
    return _streams


@triton.jit
def _gather_dequant_kernel(
    k_cache_fp8_ptr,
    k_cache_f32_ptr,
    bt_ptr,
    out_ptr,
    bt_stride_b,
    out_stride_b, out_stride_s,
    max_num_pages,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // max_num_pages
    page_idx = pid % max_num_pages

    phys_page = tl.load(bt_ptr + b * bt_stride_b + page_idx).to(tl.int64)

    fp8_page_stride = PAGE_SIZE * (HEAD_DIM + 4)
    f32_page_stride = fp8_page_stride // 4
    f32_scale_offset = PAGE_SIZE * HEAD_DIM // 4

    t_range = tl.arange(0, TOKENS_PER_PROG)
    d_range = tl.arange(0, HEAD_DIM)

    fp8_off = phys_page * fp8_page_stride + t_range[:, None] * HEAD_DIM + d_range[None, :]
    k_fp8 = tl.load(k_cache_fp8_ptr + fp8_off)

    scale_off = phys_page * f32_page_stride + f32_scale_offset + t_range
    k_scale = tl.load(k_cache_f32_ptr + scale_off)

    k_f32 = k_fp8.to(tl.float32) * k_scale[:, None]

    out_base = b * out_stride_b + page_idx * PAGE_SIZE * out_stride_s
    out_off = out_base + t_range[:, None] * out_stride_s + d_range[None, :]
    tl.store(out_ptr + out_off, k_f32)


@torch.no_grad()
def kernel(
    q_index_fp8: torch.Tensor,
    k_index_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
):
    batch_size = q_index_fp8.shape[0]
    head_dim = q_index_fp8.shape[2]
    page_size = k_index_cache_fp8.shape[1]
    max_num_pages = block_table.shape[1]
    topk = topk_indices.shape[1]
    max_seq = max_num_pages * page_size
    device = q_index_fp8.device

    topk_indices.fill_(-1)
    seq_lens_cpu = seq_lens.tolist()

    q_f32 = q_index_fp8.to(torch.float32)

    k_u8 = k_index_cache_fp8.contiguous().view(torch.uint8).reshape(-1)
    k_fp8_flat = k_u8.view(torch.float8_e4m3fn)
    k_f32_flat = k_u8.view(torch.float32)

    K_gathered = torch.empty(batch_size, max_seq, head_dim,
                             dtype=torch.float32, device=device)

    _gather_dequant_kernel[(batch_size * max_num_pages,)](
        k_fp8_flat, k_f32_flat,
        block_table, K_gathered,
        block_table.stride(0),
        K_gathered.stride(0), K_gathered.stride(1),
        max_num_pages,
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        TOKENS_PER_PROG=page_size,
        num_warps=4,
    )

    use_streams = batch_size >= 16
    if use_streams:
        n_streams = min(8, batch_size)
        streams = _get_streams(n_streams, device)

    for b in range(batch_size):
        seq_len = seq_lens_cpu[b]
        if seq_len == 0:
            continue

        ctx = torch.cuda.stream(streams[b % n_streams]) if use_streams else _null_ctx

        with ctx:
            K_b = K_gathered[b, :seq_len]
            q_b = q_f32[b]
            w_b = weights[b]

            scores = q_b @ K_b.T
            scores_relu = torch.relu(scores)
            final_scores = (scores_relu * w_b[:, None]).sum(0)

            actual_k = min(topk, seq_len)
            _, topk_pos = torch.topk(final_scores, actual_k)

            page_in_seq = (topk_pos // page_size).to(torch.long)
            offset_in_page = topk_pos % page_size
            phys_page = block_table[b, page_in_seq]
            phys_tok = phys_page * page_size + offset_in_page.to(torch.int32)
            topk_indices[b, :actual_k] = phys_tok

    if use_streams:
        for s in streams[:n_streams]:
            torch.cuda.current_stream(device).wait_stream(s)


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *a): pass


_null_ctx = _NullCtx()
