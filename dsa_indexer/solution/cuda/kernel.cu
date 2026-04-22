/*
 * DSA TopK Indexer — 3.5x base + multi-stream per-batch loop (parallel)
 *
 * Same as 3.5x but distributes per-batch ops across multiple CUDA streams to
 * enable concurrent execution. CUDA can schedule multiple streams in parallel
 * across SMs, hiding kernel launch overhead.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <float.h>
#include <stdexcept>
#include <string>
#include <vector>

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
constexpr int MAX_STREAMS = 8;

// Stream pool, lazily initialized once
static std::vector<at::cuda::CUDAStream>* get_stream_pool() {
    static std::vector<at::cuda::CUDAStream>* pool = nullptr;
    if (pool == nullptr) {
        pool = new std::vector<at::cuda::CUDAStream>();
        for (int i = 0; i < MAX_STREAMS; i++) {
            pool->push_back(at::cuda::getStreamFromPool(/*high_priority=*/false));
        }
    }
    return pool;
}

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

    // ── Q FP8 → float32  [batch, 64, 128] ───────────────────────────────────
    auto Q = q_index_fp8.to(torch::kFloat32);

    // ── K selective gather + dequantize → [batch, max_seq, 128] ─────────────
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
    }();

    // ── Fetch seq_lens to host ────────────────────────────────────────────────
    std::vector<int> sl_host(batch);
    auto main_stream = at::cuda::getCurrentCUDAStream();
    CUDA_CHECK(cudaMemcpyAsync(sl_host.data(), seq_lens.data_ptr<int>(),
                               batch*sizeof(int), cudaMemcpyDeviceToHost, main_stream.stream()));
    CUDA_CHECK(cudaStreamSynchronize(main_stream.stream()));

    // ── Build K_cat [total_tokens, 128] ──────────────────────────────────────
    std::vector<torch::Tensor> k_slices;
    std::vector<int> token_offsets(batch + 1, 0);
    int total_tokens = 0;
    for (int b = 0; b < batch; ++b) {
        int sl = sl_host[b];
        token_offsets[b] = total_tokens;
        if (sl > 0)
            k_slices.push_back(K_full[b].slice(0, 0, sl));
        total_tokens += sl;
    }
    token_offsets[batch] = total_tokens;

    auto all_topk_pos = torch::full({batch, TOPK}, -1L,
        torch::TensorOptions().dtype(torch::kInt64).device(dev));

    if (total_tokens == 0) return;

    auto K_cat  = at::cat(k_slices, 0);
    auto Q_flat = Q.reshape({batch * NUM_HEADS, HEAD_DIM});

    // ── Single large mm: [batch*64, 128] × [128, total_tokens] ───────────────
    auto scores_cat = at::mm(Q_flat, K_cat.t());  // [batch*64, total_tokens]

    // ── Vectorized relu + weighted multiply (2 kernel launches vs 64) ────────
    auto weights_col  = weights.reshape({batch * NUM_HEADS, 1});
    auto weighted_relu = at::relu(scores_cat) * weights_col;  // [batch*64, total_tokens]

    // ── Per-batch sum + topk on PARALLEL STREAMS ─────────────────────────────
    // Make all streams wait for the main stream's preceding ops (mm, relu*w).
    auto pool = get_stream_pool();
    cudaEvent_t main_done;
    CUDA_CHECK(cudaEventCreateWithFlags(&main_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(main_done, main_stream.stream()));
    for (int s = 0; s < (int)pool->size(); s++) {
        CUDA_CHECK(cudaStreamWaitEvent((*pool)[s].stream(), main_done, 0));
    }

    // Per-batch ops, distributed across streams
    std::vector<cudaEvent_t> batch_done(batch);
    for (int b = 0; b < batch; ++b) {
        int sl = sl_host[b];
        if (sl == 0) {
            batch_done[b] = nullptr;
            continue;
        }
        int s_idx = b % MAX_STREAMS;
        auto& s = (*pool)[s_idx];
        at::cuda::CUDAStreamGuard guard(s);

        int tok_start = token_offsets[b];
        auto wrl_b = weighted_relu.slice(0, b*NUM_HEADS, (b+1)*NUM_HEADS)
                                   .slice(1, tok_start, tok_start + sl)
                                   .contiguous();
        auto fs   = wrl_b.sum(0);

        int actual_k = std::min(TOPK, sl);
        auto res = at::topk(fs, actual_k, 0, true, true);
        all_topk_pos[b].narrow(0, 0, actual_k).copy_(std::get<1>(res));

        // Record event for the main stream to wait on
        cudaEvent_t evt;
        CUDA_CHECK(cudaEventCreateWithFlags(&evt, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(evt, s.stream()));
        batch_done[b] = evt;
    }

    // Make main stream wait for all batches to complete
    for (int b = 0; b < batch; b++) {
        if (batch_done[b] != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), batch_done[b], 0));
            CUDA_CHECK(cudaEventDestroy(batch_done[b]));
        }
    }
    CUDA_CHECK(cudaEventDestroy(main_done));

    // ── Vectorized physical index mapping (back on main stream) ──────────────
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
          "DSA Indexer — 3.5x base + multi-stream per-batch loop");
}
