#pragma once

#include "models/mistral5/config.h"
#include "core/layout.h"
#include <variant>

namespace ninfer::models::mistral5 {
// One request. Zero the recurrent state and convolution history on a fresh
// sequence. Sparse cache rows are initialized only when their token arrives.
template <class T>
struct DeltaState {
    T q, k, v, recurrent;
};

template <class T>
struct SparseState {
    T index, kv;
};
template <class T>
using AttentionState = std::variant<DeltaState<T>, SparseState<T>>;

struct StateLayout {
    std::vector<AttentionState<TensorRegion>> blocks;
    std::size_t recurrent_bytes, bytes;
    int capacity;
    [[nodiscard]] AttentionState<Tensor> bind(std::size_t block, MemorySpan backing) const;
};

[[nodiscard]] StateLayout plan_state(const Config&, int capacity);
} // namespace ninfer::models::mistral5
