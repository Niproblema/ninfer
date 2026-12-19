#pragma once
#include "core/arena.h"
#include "core/device.h"

namespace ninfer::ops {

// One contiguous sequence. Pack BF16 index vectors [128,N] (normalized keys
// or flattened query heads) into U8 [132,N], and BF16 K,V [256,N] into U8
// [528,N]. Each row holds E4M3FN codes in input order then FP32 scales per
// 128 values, rounding max(absmax,floor)/448 upward to a power of two.
// Floors are 1e-10 for the index and zero for KV. Zero-scale groups decode to zero.
void pack_sparse_index(const Tensor& x, Tensor& packed, CudaExecutionView);
void pack_sparse_kv(const Tensor& k, const Tensor& v, Tensor& packed, CudaExecutionView);

// T suffix queries of a C-position cache, 1<=T<=C<=2^20. For query t, select
// min(2048,C-T+t+1) causal positions by sum_h weight_h*relu(q_h dot k)/sqrt(512).
// Break ties by lower position. Packed q[132,4*T], k[132,C], BF16 weights[4,T].
// I32 ids[2048,T] in unspecified order with -1 padding. Capacity covers all
// smaller valid extents at an aligned arena origin. Arena cursor restored on return.
[[nodiscard]] std::size_t sparse_index_workspace_capacity_bytes(int tokens, int context);
void sparse_index(const Tensor& q, const Tensor& k, const Tensor& weights, Tensor& ids,
                  MemoryArena&, CudaExecutionView);

// BF16 q and output [256,16,T]. Packed KV [528,C]. Attend to the selected
// positions with FP32 softmax(q dot k / 16). IDs must follow sparse_index's
// contract. All tensors contiguous on the execution device. Packed rows are
// 4-byte aligned. Writes disjoint from inputs. Only sparse_index needs scratch.
void sparse_mqa(const Tensor& q, const Tensor& kv, const Tensor& ids, Tensor& output,
                CudaExecutionView);
} // namespace ninfer::ops
