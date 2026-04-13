# DSA Indexer Optimization: Lessons Learned

## Problem Statement

The DSA TopK Indexer computes sparse attention index scores and selects the
top-2048 tokens per batch element:

```
score[t] = sum_h( w[h] * relu(Q[h,:] @ K[t,:]) )
topk(score, 2048) -> physical page indices
```

Inputs: FP8 queries, FP8+scale paged K-cache, float32 weights, int32 seq_lens/block_table.
Output: int32 physical token indices (top-2048 per batch element, -1 padded).

Constants: 64 heads, 128 head_dim, 64 page_size, 2048 topk.
Workloads: batch 1-31, seq_len 64-5824, 128 workloads total.

---

## The Correctness Wall

The single most important lesson: **the evaluation demands element-wise exact
match of int32 output indices** (atol=0.01, rtol=0.01). Since physical indices
are in the thousands, this is effectively a zero-tolerance comparison.

This means the topk selection must return the *same tokens in the same sorted
order* as the reference. Any floating-point divergence in the scores — no matter
how small — can flip a borderline token pair and cascade through the sorted output.

### What breaks exact match

Every attempt below was tested and proven to produce different float32 intermediate
values, leading to different topk selections and benchmark failure:

| Optimization | Why it fails |
|---|---|
| **Triton `tl.dot`** | Uses TF32 or different accumulation order than cuBLAS `torch.matmul` |
| **`torch.bmm` (batched matmul)** | Bit-identical per-element, but downstream `(A*B).sum()` on a *non-contiguous view* of the BMM result uses a different reduction kernel than the same operation on a *contiguous* per-batch matmul result |
| **`torch.einsum('bhn,bh->bn', ...)`** | Different internal reduction path than `(A * B[:,:,None]).sum(dim=1)` — max diff ~4e-6 |
| **In-place `scores.mul_(w)`** then `.sum()` | `(A*B).sum()` may fuse into a single multiply-reduce kernel; `.mul_()` then `.sum()` are two separate kernels with different accumulation |
| **`torch.compile(mode='reduce-overhead')`** | Fuses relu + weighted_sum, changing the reduction path. 16/128 passed, 112 failed. |
| **Batched `torch.topk` across batch elements** | NaN values (from random int8 test data interpreted as float32 scales) cause non-deterministic sort ordering that depends on array size |

### The fundamental constraint

To match the reference, we must replicate its **exact** sequence of operations
on **exactly-shaped** tensors:

```python
scores = q_b @ K_b.T             # cuBLAS matmul [64, 128] x [128, seq_len]
scores_relu = torch.relu(scores)  # out-of-place relu -> new contiguous tensor
final = (scores_relu * w[:, None]).sum(0)  # fused multiply-reduce on contiguous [64, seq_len]
_, pos = torch.topk(final, k)     # topk on [seq_len] with exact NaN ordering
```

Changing any of: the matmul dimensions (padding), the tensor contiguity/strides
for the reduction, or the topk array size — produces different results.

---

## K-Cache Memory Layout

The `k_index_cache_fp8` tensor has shape `[num_pages, 64, 1, 132]` dtype int8,
with **standard contiguous strides** `[8448, 132, 132, 1]`.

Per-token layout in memory: `[128 FP8 bytes][4 scale bytes]` (interleaved).

The reference dequant does a flat reinterpretation:
```python
flat = k_u8.view(N, 8448)       # flat bytes per page
fp8  = flat[:, :8192]           # first 8192 bytes -> [N, 64, 128] FP8
scale = flat[:, 8192:]          # last 256 bytes -> [N, 64] float32
K = fp8.to(f32) * scale
```

This works because `flat[:, t*128+d]` picks bytes that cycle through the
interleaved tokens in a specific repeating pattern. The result is **not** a
clean per-token dequant — it's a specific byte-level reinterpretation that both
the reference and our solution must agree on.

For the Triton dequant kernel, we access the same byte offsets:
- FP8 value: `page_base + t * 128 + d` (in the fp8-typed flat view)
- Scale: `page_base_f32 + scale_offset_f32 + t` (in the f32-typed flat view)

The dual-view trick (`k_u8.view(float8)` and `k_u8.view(float32)`) avoids any
memory copies while giving type-safe access to both regions.

---

## What Actually Worked

### 1. Fused Triton Gather+Dequant Kernel

Replaces 5 separate PyTorch ops (index gather, 2x `.contiguous()` copy,
fp8-to-f32 cast, scale multiply) with a single Triton kernel launch.

```
Grid: (batch_size * max_num_pages,)
Each program: load block_table -> physical page -> load FP8 + scale -> dequant -> store
```

Saves ~0.5ms on large workloads by eliminating intermediate tensor allocations
and kernel launch overhead.

### 2. Adaptive CUDA Stream Parallelism

For `batch_size >= 16`, distribute the per-batch loop across 8 CUDA streams:

```python
with torch.cuda.stream(streams[b % 8]):
    scores = q_b @ K_b.T
    ...topk...
```

Each batch element's operations are independent (different rows of K_gathered,
different weights, different output rows). Streams allow the GPU to overlap
operations from different batch elements.

**Threshold matters**: streams add overhead (~5us per context switch). For small
batches (< 16), the overhead exceeds the parallelism benefit. The threshold of
16 was empirically chosen to maximize average speedup across all 128 workloads.

### 3. Pre-fetched seq_lens

`seq_lens.tolist()` does a single GPU->CPU sync for all batch elements, avoiding
per-element syncs in the loop. This was already in the original code and remains
important.

---

## Performance Summary

| | Local B200 | Modal B200 |
|---|---|---|
| Pass rate | 128/128 | 128/128 |
| Avg speedup | 1.66x | 1.74x |
| Min | 1.22x | 1.08x |
| Max | 3.32x | 3.88x |

Speedup distribution (local):
- <1.5x: 36 workloads (small batch/seq, Python overhead dominates)
- 1.5-2x: 80 workloads (typical)
- 2-3x: 11 workloads
- 3-5x: 1 workload

---

## Profiling Breakdown (batch=30, max_pages=91)

| Stage | Time | % |
|---|---|---|
| Triton gather+dequant | ~0.5 ms | 10% |
| Q fp8->f32 | ~0.05 ms | 1% |
| Per-batch loop (matmul+relu+wsum+topk+idx) | ~4.5 ms | 89% |

Within the loop:
- `torch.topk`: ~1.7 ms (30 calls, each sorting ~5824 elements)
- `(relu * w).sum()`: ~1.2 ms
- matmul: ~0.15 ms
- Python overhead: ~1.5 ms (300 kernel launches at ~5us each)

The topk and Python launch overhead are the dominant bottlenecks, but cannot be
batched due to the correctness constraints above.

---

## Ideas Not Pursued (and Why)

1. **Radix-select topk in Triton**: Would bypass torch.topk overhead. TRT-LLM
   achieves 7.4x over torch.topk. However, must exactly replicate torch.topk's
   NaN ordering behavior for correctness, which is undocumented and
   implementation-dependent.

2. **FP8 tensor core matmul via `tl.dot`**: Would use 10 PFLOPS FP8 path instead
   of 5 PFLOPS FP32. Blocked by the requirement to match cuBLAS float32 results
   bit-for-bit.

3. **CUDA Graph capture**: The per-batch loop has dynamic shapes (seq_len varies),
   preventing graph capture. Padding to max_seq changes reduction behavior.

4. **`torch.compile` with `fullgraph=True`**: Compilation succeeds but the
   inductor backend fuses operations differently, changing float32 results.
   Only 16/128 workloads passed.

---

## Key Takeaways

1. **Profile the evaluation harness, not just the kernel.** The strictness of
   correctness checking (exact int32 match) was the binding constraint, not
   compute throughput.

2. **Float32 is not associative.** `(A*B).sum()` on different tensor shapes,
   strides, or via different PyTorch API calls (`einsum` vs `broadcast+sum`)
   produces different results. Even in-place vs out-of-place changes the
   reduction kernel selection.

3. **NaN from random test data is a trap.** Random int8 bytes reinterpreted as
   float32 scales frequently produce NaN. NaN propagates through matmul/relu/sum
   and causes non-deterministic topk ordering that depends on array size.

4. **CUDA streams help for large batches but hurt for small ones.** The context
   switch overhead (~5us) is only amortized when there are enough independent
   operations to overlap. An adaptive threshold is essential.

5. **Triton's value is in memory-bound fusion, not compute.** The gather+dequant
   kernel saves time by eliminating intermediate allocations and kernel launches,
   not by faster arithmetic. For compute-bound ops (matmul), cuBLAS remains
   necessary for correctness.
