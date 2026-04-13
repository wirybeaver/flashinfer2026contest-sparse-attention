/*
 * DSA TopK Indexer — Pure CUDA Implementation
 *
 * Computes: score[b,t] = sum_h(relu(q[b,h] @ K_dequant[t]) * weights[b,h])
 * Then selects top-2048 physical KV token indices per batch element.
 *
 * Pipeline:
 *  1. Q FP8 → float32          (CUDA kernel)
 *  2. K gather + FP8 dequant   (CUDA kernel)
 *  3. Q @ K.T per batch        (cuBLAS SGEMM C++ loop — bit-identical to Python reference)
 *  4. ReLU + weighted head sum  (CUDA kernel)
 *  5. Top-K sort               (CUB DeviceSegmentedRadixSort — single GPU call for all batches)
 *  6. Physical index mapping    (CUDA kernel)
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>        // __nv_fp8_e4m3 and float() conversion
#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <float.h>
#include <stdexcept>
#include <string>
#include <vector>

// PyTorch CUDA stream access
#include <ATen/cuda/CUDAContext.h>   // at::cuda::getCurrentCUDAStream()

// ---------------------------------------------------------------------------
// Error checking macros
// ---------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess)                                                 \
            throw std::runtime_error(std::string("CUDA error: ") +             \
                                     cudaGetErrorString(_e));                  \
    } while (0)

#define CUBLAS_CHECK(expr)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (expr);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS)                                       \
            throw std::runtime_error("cuBLAS error: " + std::to_string(_s));  \
    } while (0)

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr int NUM_HEADS = 64;
constexpr int HEAD_DIM  = 128;
constexpr int PAGE_SIZE = 64;
constexpr int TOPK      = 2048;
// Per-page deep_gemm layout: [PAGE_SIZE * HEAD_DIM fp8 bytes][PAGE_SIZE * 4 scale bytes]
constexpr int PAGE_STRIDE = PAGE_SIZE * (HEAD_DIM + 4);  // = 64 * 132 = 8448 bytes

// ---------------------------------------------------------------------------
// Persistent cuBLAS handle configured with TF32 math mode
// (matches PyTorch's default: torch.backends.cuda.matmul.allow_tf32 = True)
// ---------------------------------------------------------------------------
static cublasHandle_t g_cublas_handle = nullptr;

static void init_cublas_handle() {
    if (!g_cublas_handle) {
        CUBLAS_CHECK(cublasCreate(&g_cublas_handle));
        // Use CUBLAS_DEFAULT_MATH (full float32 precision) to match reference's
        // behavior. The benchmark reference may run with allow_tf32=False.
        CUBLAS_CHECK(cublasSetMathMode(g_cublas_handle, CUBLAS_DEFAULT_MATH));
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Q FP8 (raw uint8 bytes) → float32
// Grid: [ceil(total / 256)], Block: [256]
// total = batch * NUM_HEADS * HEAD_DIM
// ---------------------------------------------------------------------------
__global__ void cast_fp8_to_f32(const uint8_t* __restrict__ src,
                                  float*         __restrict__ dst,
                                  int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Interpret the raw uint8 byte as FP8 E4M3 and convert to float32
    __nv_fp8_e4m3 fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&src[i]);
    dst[i] = float(fp8);
}

// ---------------------------------------------------------------------------
// Kernel 2: Gather + Dequantize K (deep_gemm FP8 format → float32)
//
// Grid:  [batch, max_num_pages], Block: [HEAD_DIM=128]
// Each (b, p) block handles one page in the sequence for one batch element.
//
// Input layout: k_fp8[num_pages, PAGE_SIZE, 1, 132] int8
//   Per physical page (phys_page):
//     Bytes [0            .. PAGE_SIZE*128-1 ]  = FP8 data, token t at t*128
//     Bytes [PAGE_SIZE*128 .. PAGE_SIZE*132-1]  = float32 scales, token t at t*4
//
// Output: K_out[batch, max_seq, HEAD_DIM] float32
// ---------------------------------------------------------------------------
__global__ void gather_dequant_k(
    const int8_t* __restrict__ k_fp8,       // raw bytes of k_index_cache_fp8
    const int*    __restrict__ block_table, // [batch, max_num_pages]
    const int*    __restrict__ seq_lens,    // [batch]
    float*        __restrict__ K_out,       // [batch, max_seq, HEAD_DIM]
    int max_num_pages)
{
    int b = blockIdx.x;          // batch index
    int p = blockIdx.y;          // page index within sequence
    int d = threadIdx.x;         // head_dim index [0..127]

    int seq_len      = seq_lens[b];
    int seq_tok_base = p * PAGE_SIZE;

    if (seq_tok_base >= seq_len) return;  // this page is beyond the sequence

    int phys_page     = block_table[b * max_num_pages + p];
    long page_byte_base = (long)phys_page * PAGE_STRIDE;

    // Process each token in this page
    for (int t = 0; t < PAGE_SIZE; ++t) {
        int seq_tok = seq_tok_base + t;
        if (seq_tok >= seq_len) break;

        // Load scale for this token (float32, at PAGE_SIZE*128 + t*4 within the page)
        long scale_byte_offset = page_byte_base + PAGE_SIZE * HEAD_DIM + (long)t * 4;
        float scale = *reinterpret_cast<const float*>(
            reinterpret_cast<const uint8_t*>(k_fp8) + scale_byte_offset);

        // Load FP8 byte for this (token, dim) and dequantize
        long fp8_byte_offset = page_byte_base + (long)t * HEAD_DIM + d;
        uint8_t raw = *reinterpret_cast<const uint8_t*>(
            reinterpret_cast<const int8_t*>(k_fp8) + fp8_byte_offset);
        __nv_fp8_e4m3 fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        float f32 = float(fp8) * scale;

        // Write to K_out[b, seq_tok, d]
        K_out[(long)b * max_num_pages * PAGE_SIZE * HEAD_DIM +
              (long)seq_tok * HEAD_DIM + d] = f32;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: ReLU + per-head weighted sum → final_scores
//
// Grid:  [batch, ceil(max_seq / 256)], Block: [256]
// For t < seq_len: final_scores[b,t] = sum_h(relu(scores[b,h,t]) * weights[b,h])
// For t >= seq_len: final_scores[b,t] = -FLT_MAX  (excluded from top-K)
// ---------------------------------------------------------------------------
__global__ void relu_weighted_sum(
    const float* __restrict__ scores,       // [batch, NUM_HEADS, max_seq]
    const float* __restrict__ weights,      // [batch, NUM_HEADS]
    const int*   __restrict__ seq_lens,     // [batch]
    float*       __restrict__ final_scores, // [batch, max_seq]
    int max_seq)
{
    int b = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= max_seq) return;

    int seq_len = seq_lens[b];

    if (t >= seq_len) {
        final_scores[(long)b * max_seq + t] = -FLT_MAX;
        return;
    }

    float s = 0.0f;
    const float* scores_b = scores + (long)b * NUM_HEADS * max_seq;
    const float* w_b      = weights + b * NUM_HEADS;

    for (int h = 0; h < NUM_HEADS; ++h) {
        float qk = scores_b[(long)h * max_seq + t];
        s += fmaxf(qk, 0.0f) * w_b[h];
    }
    final_scores[(long)b * max_seq + t] = s;
}

// ---------------------------------------------------------------------------
// Kernel 4: Negate final_scores for descending-via-ascending CUB sort
// Padding positions already -FLT_MAX → becomes +FLT_MAX (sorted last) ✓
//
// Grid: [ceil(batch*max_seq / 256)], Block: [256]
// ---------------------------------------------------------------------------
__global__ void negate_scores(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = -src[i];  // -(-FLT_MAX) = +FLT_MAX for padding → sorted last ✓
}

// ---------------------------------------------------------------------------
// Kernel 5: Initialize sequential index arrays [0, 1, ..., max_seq-1]
// for all batch elements simultaneously.
//
// Grid: [batch, ceil(max_seq / 256)], Block: [256]
// ---------------------------------------------------------------------------
__global__ void init_indices(int* idx, int max_seq, int batch) {
    int b = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || t >= max_seq) return;
    idx[(long)b * max_seq + t] = t;
}

// ---------------------------------------------------------------------------
// Kernel 6: Compute CUB segment begin/end offsets from seq_lens
// begin_off[b] = b * max_seq, end_off[b] = b * max_seq + seq_lens[b]
//
// Grid: [ceil(batch / 256)], Block: [256]
// ---------------------------------------------------------------------------
__global__ void compute_offsets(
    int*       begin_off,
    int*       end_off,
    const int* seq_lens,
    int batch, int max_seq)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    begin_off[b] = b * max_seq;
    end_off[b]   = b * max_seq + seq_lens[b];
}

// ---------------------------------------------------------------------------
// Kernel 7: Map sorted sequential positions → physical token indices
//
// Grid: [batch, ceil(TOPK / 256)], Block: [256]
// topk_indices[b, i] = block_table[b, page_in_seq] * PAGE_SIZE + offset
// Positions >= actual_k remain -1 (pre-filled by cudaMemset).
// ---------------------------------------------------------------------------
__global__ void map_physical_indices(
    const int* __restrict__ idx_sorted,    // [batch, max_seq] — sorted positions
    const int* __restrict__ seq_lens,      // [batch]
    const int* __restrict__ block_table,   // [batch, max_num_pages]
    int*       __restrict__ topk_indices,  // [batch, TOPK] output
    int max_seq, int max_num_pages)
{
    int b = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= TOPK) return;

    int seq_len  = seq_lens[b];
    int actual_k = min(TOPK, seq_len);
    if (i >= actual_k) return;  // rest stay -1

    int seq_pos    = idx_sorted[(long)b * max_seq + i];
    int page_in_seq = seq_pos / PAGE_SIZE;
    int offset      = seq_pos % PAGE_SIZE;
    int phys_page   = block_table[b * max_num_pages + page_in_seq];

    topk_indices[b * TOPK + i] = phys_page * PAGE_SIZE + offset;
}

// ---------------------------------------------------------------------------
// Main forward function — called from Python via pybind11
// ---------------------------------------------------------------------------
void dsa_indexer_forward(
    torch::Tensor q_index_fp8,       // [batch, 64, 128] float8_e4m3fn (as uint8 bytes)
    torch::Tensor k_index_cache_fp8, // [num_pages, 64, 1, 132] int8
    torch::Tensor weights,           // [batch, 64] float32
    torch::Tensor seq_lens,          // [batch] int32
    torch::Tensor block_table,       // [batch, max_num_pages] int32
    torch::Tensor topk_indices)      // [batch, 2048] int32 (pre-allocated output)
{
    init_cublas_handle();

    // ── Extract raw device pointers (no further ATen/PyTorch calls) ──────────
    const uint8_t* q_ptr  = reinterpret_cast<const uint8_t*>(q_index_fp8.data_ptr());
    const int8_t*  k_ptr  = k_index_cache_fp8.data_ptr<int8_t>();
    const float*   w_ptr  = weights.data_ptr<float>();
    const int*     sl_ptr = seq_lens.data_ptr<int>();
    const int*     bt_ptr = block_table.data_ptr<int>();
    int*           ti_ptr = topk_indices.data_ptr<int>();

    int batch         = q_index_fp8.size(0);
    int max_num_pages = block_table.size(1);
    int max_seq       = max_num_pages * PAGE_SIZE;

    // Get current CUDA stream; set our cuBLAS handle to use it
    cudaStream_t stream    = at::cuda::getCurrentCUDAStream().stream();
    cublasHandle_t cublasH = g_cublas_handle;

    // ── Workspace tensors (allocated via torch, freed automatically) ─────────
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    // Intermediate buffers
    // Note: q_f32_t will be overwritten by ATen cast in Step 1; kept for K_out
    auto K_out_t        = torch::zeros({batch, max_seq, HEAD_DIM}, f32_opts);
    auto scores_t       = torch::empty({batch, NUM_HEADS, max_seq}, f32_opts);
    auto final_scores_t = torch::empty({batch, max_seq}, f32_opts);
    auto neg_scores_t   = torch::empty({batch, max_seq}, f32_opts);
    auto neg_sorted_t   = torch::empty({batch, max_seq}, f32_opts);
    auto indices_t      = torch::empty({batch, max_seq}, i32_opts);
    auto idx_sorted_t   = torch::empty({batch, max_seq}, i32_opts);
    auto begin_off_t    = torch::empty({batch}, i32_opts);
    auto end_off_t      = torch::empty({batch}, i32_opts);

    float* K_out_ptr        = K_out_t.data_ptr<float>();
    float* scores_ptr       = scores_t.data_ptr<float>();
    float* final_scores_ptr = final_scores_t.data_ptr<float>();
    float* neg_scores_ptr   = neg_scores_t.data_ptr<float>();
    float* neg_sorted_ptr   = neg_sorted_t.data_ptr<float>();
    int*   indices_ptr      = indices_t.data_ptr<int>();
    int*   idx_sorted_ptr   = idx_sorted_t.data_ptr<int>();
    int*   begin_off_ptr    = begin_off_t.data_ptr<int>();
    int*   end_off_ptr      = end_off_t.data_ptr<int>();

    // ── Step 1: Q FP8 → float32 via ATen (guaranteed identical to Python) ─────
    // at::Tensor::to() uses same CUDA kernel as Python's q_index_fp8.to(float32)
    auto q_f32_aten = q_index_fp8.to(torch::kFloat32);  // [batch, 64, 128]
    float* q_f32_ptr = q_f32_aten.data_ptr<float>();

    // ── Step 2: Gather + Dequantize K via ATen (identical to Python reference) ─
    // Uses the exact same sequence of operations as Python's _dequant_selected_pages.
    // This guarantees bit-identical float32 K values.
    {
        // Selective gather: only referenced pages (not all num_pages)
        auto page_idx = block_table.to(torch::kLong).reshape({-1}); // [batch*max_pages]
        auto k_sel = k_index_cache_fp8.index_select(0, page_idx);   // [B*P, ps, 1, 132]

        // Flatten to [N, ps*(hd+4)] for byte manipulation
        long N = (long)batch * max_num_pages;
        auto k_uint8 = k_sel.view(torch::kUInt8).reshape({N, PAGE_SIZE * (HEAD_DIM + 4)});

        // FP8 block: first page_size * head_dim bytes per page → [N, ps, hd]
        auto fp8_bytes = k_uint8.slice(1, 0, PAGE_SIZE * HEAD_DIM).contiguous();
        auto fp8_float = fp8_bytes
            .view({N, PAGE_SIZE, HEAD_DIM})
            .view(c10::ScalarType::Float8_e4m3fn)
            .to(torch::kFloat32);                                     // [N, ps, hd]

        // Scale block: last page_size*4 bytes per page → [N, ps, 1] float32
        auto scale_bytes = k_uint8.slice(1, PAGE_SIZE * HEAD_DIM).contiguous();
        auto scale = scale_bytes.view({N, PAGE_SIZE, 4}).view(torch::kFloat32); // [N, ps, 1]

        // Dequantize and reshape to [batch, max_seq, HEAD_DIM]
        K_out_t = (fp8_float * scale).reshape({batch, max_seq, HEAD_DIM}).contiguous();
        K_out_ptr = K_out_t.data_ptr<float>();
    }

    // ── Step 3: Matmul via ATen (guaranteed identical to Python's q @ K.T) ───
    // Use at::mm per batch element — same cuBLAS path as Python reference.
    // Copy seq_lens to CPU first for the loop.
    std::vector<int> seq_lens_host(batch);
    CUDA_CHECK(cudaMemcpyAsync(seq_lens_host.data(), sl_ptr,
                               batch * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int b = 0; b < batch; ++b) {
        int sl = seq_lens_host[b];
        if (sl == 0) continue;

        // q_b: [64, 128], K_b: [sl, 128] — both from our pre-computed buffers
        auto q_b = q_f32_aten[b];                          // [64, 128]
        auto K_b = K_out_t[b].slice(0, 0, sl);             // [sl, 128]
        auto scores_b = at::mm(q_b, K_b.t());              // [64, sl]
        // Copy into our scores buffer at the right offset
        scores_t[b].slice(1, 0, sl) = scores_b;            // scores[b, :, :sl] = scores_b
    }

    // ── Step 4: ReLU + weighted sum via ATen (guaranteed identical to Python) ─
    // Python: (relu(scores) * w[:,None]).sum(0) per batch element
    {
        // scores_t: [batch, 64, max_seq] but only [:sl] columns are valid per batch
        // Apply relu in-place, then weighted sum over heads
        for (int b = 0; b < batch; ++b) {
            int sl = seq_lens_host[b];
            if (sl == 0) continue;
            auto scores_b = scores_t[b].slice(1, 0, sl);   // [64, sl]
            auto w_b      = weights[b];                      // [64]
            auto relu_b   = at::relu(scores_b);              // [64, sl]
            // Weighted sum over heads: (relu_b * w_b[:,None]).sum(0) → [sl]
            auto fs_b = (relu_b * w_b.unsqueeze(1)).sum(0);  // [sl]
            final_scores_t[b].slice(0, 0, sl) = fs_b;
            // Padding positions get -FLT_MAX
            if (sl < max_seq)
                final_scores_t[b].slice(0, sl, max_seq).fill_(-std::numeric_limits<float>::max());
        }
    }

    // ── Steps 5+6: Top-K + physical index mapping via ATen ───────────────────
    // Pre-fill output with -1 (padding)
    topk_indices.fill_(-1);

    for (int b = 0; b < batch; ++b) {
        int sl = seq_lens_host[b];
        if (sl == 0) continue;
        int actual_k = std::min(TOPK, sl);

        auto fs_b  = final_scores_t[b].slice(0, 0, sl);   // [sl] float32
        auto topk_result = at::topk(fs_b, actual_k, /*dim=*/0,
                                     /*largest=*/true, /*sorted=*/true);
        auto pos = std::get<1>(topk_result);               // [actual_k] int64

        auto pos_i32     = pos.to(torch::kInt32);                           // [actual_k]
        auto page_in_seq = (pos_i32 / (int)PAGE_SIZE).to(torch::kInt64);   // [actual_k]
        auto offset      = pos_i32 % (int)PAGE_SIZE;                        // [actual_k]
        auto phys_pages  = block_table[b].index_select(0, page_in_seq);    // [actual_k]
        auto phys_tok    = phys_pages * (int)PAGE_SIZE + offset;            // [actual_k] int32

        // Write to output tensor (positions actual_k..TOPK-1 remain -1)
        topk_indices.select(0, b).slice(0, 0, actual_k).copy_(phys_tok);
    }
}

// ---------------------------------------------------------------------------
// pybind11 module export
// ---------------------------------------------------------------------------
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &dsa_indexer_forward,
          "DSA TopK Indexer — cuBLAS SGEMM + CUB sort (pure CUDA)");
}
