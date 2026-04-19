/*
 * DSA TopK Indexer — Single Large GEMM + Sequential TopK
 *
 * Key insight: instead of 32 per-batch mm calls (even with 4 streams),
 * concatenate all Q and K into a single [batch*heads, 128] × [128, total_tokens]
 * matmul. ONE cuBLAS call for all batches → much better SM utilization.
 *
 * Correctness: since K=128 is small, cuBLAS computes each dot product in
 * the same order regardless of matrix size → identical float32 results.
 * Sequential per-batch topk ensures exact results vs reference.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <float.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <array>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define CUDA_CHECK(expr) \
    do { cudaError_t _e = (expr); \
         if (_e != cudaSuccess) throw std::runtime_error( \
             std::string("CUDA error: ") + cudaGetErrorString(_e)); } while(0)

constexpr int NUM_HEADS = 64;
constexpr int HEAD_DIM  = 128;
constexpr int PAGE_SIZE = 64;
constexpr int TOPK      = 2048;

void dsa_indexer_forward(
    torch::Tensor q_index_fp8,
    torch::Tensor k_index_cache_fp8,
    torch::Tensor weights,
    torch::Tensor seq_lens,
    torch::Tensor block_table,
    torch::Tensor topk_indices)
{
    int batch         = q_index_fp8.size(0);
    int max_num_pages = block_table.size(1);
    int max_seq       = max_num_pages * PAGE_SIZE;
    torch::Device dev = q_index_fp8.device();

    topk_indices.fill_(-1);

    // ── Q FP8 → float32 ───────────────────────────────────────────────────────
    auto Q = q_index_fp8.to(torch::kFloat32);  // [batch, 64, 128]

    // ── K selective gather + dequantize ──────────────────────────────────────
    auto K_full = [&]() {
        auto pi   = block_table.to(torch::kLong).reshape({-1});
        auto k_sel= k_index_cache_fp8.index_select(0, pi);
        long N    = (long)batch * max_num_pages;
        auto ku8  = k_sel.view(torch::kUInt8).reshape({N, PAGE_SIZE*(HEAD_DIM+4)});
        auto fp8b = ku8.slice(1, 0, PAGE_SIZE*HEAD_DIM).contiguous();
        auto fp8f = fp8b.view({N,PAGE_SIZE,HEAD_DIM})
                        .view(c10::ScalarType::Float8_e4m3fn)
                        .to(torch::kFloat32);
        auto scb  = ku8.slice(1, PAGE_SIZE*HEAD_DIM).contiguous();
        auto sc   = scb.view({N,PAGE_SIZE,4}).view(torch::kFloat32);
        return (fp8f * sc).reshape({batch, max_seq, HEAD_DIM}).contiguous();
    }();  // [batch, max_seq, 128]

    // ── Fetch seq_lens to host ────────────────────────────────────────────────
    std::vector<int> sl_host(batch);
    {
        cudaStream_t cs = at::cuda::getCurrentCUDAStream().stream();
        CUDA_CHECK(cudaMemcpyAsync(sl_host.data(), seq_lens.data_ptr<int>(),
                                   batch*sizeof(int), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaStreamSynchronize(cs));
    }

    // ── Build concatenated K_cat [total_tokens, 128] ─────────────────────────
    // Slice K[b, :sl_b, :] for each batch and concatenate.
    // This avoids padding overhead and lets us do ONE large mm.
    std::vector<torch::Tensor> k_slices;
    std::vector<int> token_offsets(batch + 1, 0);
    int total_tokens = 0;
    for (int b = 0; b < batch; ++b) {
        int sl = sl_host[b];
        token_offsets[b] = total_tokens;
        if (sl > 0) {
            k_slices.push_back(K_full[b].slice(0, 0, sl));
        }
        total_tokens += sl;
    }
    token_offsets[batch] = total_tokens;

    torch::Tensor all_topk_pos = torch::full({batch, TOPK}, -1L,
        torch::TensorOptions().dtype(torch::kInt64).device(dev));

    if (total_tokens == 0) {
        return;  // All sequences are empty
    }

    auto K_cat = at::cat(k_slices, 0);  // [total_tokens, 128]

    // ── ONE large mm: Q_flat × K_cat.T ───────────────────────────────────────
    // Q_flat [batch*64, 128] × K_cat.T [128, total_tokens] → [batch*64, total_tokens]
    auto Q_flat = Q.reshape({batch * NUM_HEADS, HEAD_DIM});  // [batch*64, 128]
    auto scores_cat = at::mm(Q_flat, K_cat.t());  // [batch*64, total_tokens]

    // ── Per-batch: extract scores, relu+weighted_sum, topk ───────────────────
    for (int b = 0; b < batch; ++b) {
        int sl = sl_host[b];
        if (sl == 0) continue;

        int tok_start = token_offsets[b];
        // Extract scores for batch b: rows [b*64 .. (b+1)*64), cols [tok_start .. tok_start+sl)
        auto scores_b = scores_cat.slice(0, b*NUM_HEADS, (b+1)*NUM_HEADS)
                                   .slice(1, tok_start, tok_start + sl);  // [64, sl]

        auto w_b  = weights[b];
        auto fs   = (at::relu(scores_b) * w_b.unsqueeze(1)).sum(0);  // [sl]

        int actual_k = std::min(TOPK, sl);
        auto res  = at::topk(fs, actual_k, 0, true, true);
        all_topk_pos[b].narrow(0, 0, actual_k).copy_(std::get<1>(res));
    }

    // ── Vectorized physical index mapping ─────────────────────────────────────
    auto valid_mask = all_topk_pos >= 0;
    auto safe_pos   = all_topk_pos.clamp_min(0).to(torch::kInt32);
    auto pg_in_seq  = (safe_pos / (int)PAGE_SIZE).to(torch::kLong);
    auto offset_t   = safe_pos % (int)PAGE_SIZE;

    auto bt_base    = torch::arange(batch,
        torch::TensorOptions().dtype(torch::kInt64).device(dev)) * (long)max_num_pages;
    auto gather_idx = (bt_base.unsqueeze(1) + pg_in_seq).reshape({-1});
    auto bt_flat    = block_table.reshape({-1});
    auto phys_pages = bt_flat.index_select(0, gather_idx).reshape({batch, TOPK});
    auto phys_toks  = phys_pages * (int)PAGE_SIZE + offset_t;

    topk_indices.copy_(torch::where(valid_mask, phys_toks,
                                    phys_toks.new_full({}, -1)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &dsa_indexer_forward,
          "DSA Indexer — single large GEMM + per-batch topk");
}
