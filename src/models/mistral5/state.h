#pragma once

#include "models/mistral5/config.h"
#include "core/layout.h"
#include "core/device.h"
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
    // A snapshot represents the exact committed length at capture. Recurrent
    // state cannot be truncated. The owner retains this length with the image,
    // orders stream completion before publication and keeps both ranges alive.
    // State is device storage. A disjoint image can be pinned host or device.
    [[nodiscard]] std::size_t snapshot_bytes(int committed) const;
    void save(int committed, ConstMemorySpan state, MemorySpan image, CudaExecutionView) const;
    void restore(int committed, ConstMemorySpan image, MemorySpan state, CudaExecutionView) const;

    [[nodiscard]] AttentionState<Tensor> bind(std::size_t block, MemorySpan backing) const;
};

[[nodiscard]] StateLayout plan_state(const Config&, int capacity);
} // namespace ninfer::models::mistral5
