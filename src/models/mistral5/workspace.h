#pragma once

#include "core/tensor.h"

namespace ninfer::models::mistral5 {

struct DeltaBuffers {
    Tensor q, k, v, beta, decay, gate, read, projection;

    template <class Arena>
    DeltaBuffers(Arena& a, int t)
        : q(a.alloc(DType::BF16, {3072, t})), k(a.alloc(DType::BF16, {9216, t})),
          v(a.alloc(DType::BF16, {4608, t})), beta(a.alloc(DType::BF16, {72, t})),
          decay(a.alloc(DType::BF16, {24, t})), gate(a.alloc(DType::BF16, {1536, t})),
          read(a.alloc(DType::BF16, {64, 24, t})), projection(a.alloc(DType::BF16, {9216, t})) {}
};

struct SparseBuffers {
    Tensor q, k, v, read, norm, index_q, index_k, norm_k, weights, packed, ids;

    template <class Arena>
    SparseBuffers(Arena& a, int t)
        : q(a.alloc(DType::BF16, {4096, t})), k(a.alloc(DType::BF16, {256, t})),
          v(a.alloc(DType::BF16, {256, t})), read(a.alloc(DType::BF16, {256, 16, t})),
          norm(a.alloc(DType::BF16, {3072, t})), index_q(a.alloc(DType::BF16, {512, t})),
          index_k(a.alloc(DType::BF16, {128, t})), norm_k(a.alloc(DType::BF16, {128, t})),
          weights(a.alloc(DType::BF16, {4, t})), packed(a.alloc(DType::U8, {132, 4 * t})),
          ids(a.alloc(DType::I32, {2048, t})) {}
};
} // namespace ninfer::models::mistral5
