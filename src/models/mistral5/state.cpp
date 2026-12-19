#include "models/mistral5/state.h"
#include "core/transfer.h"
#include <stdexcept>

namespace ninfer::models::mistral5 {

StateLayout plan_state(const Config& cfg, int capacity) {
    if (capacity <= 0 || capacity > cfg.max_context)
        throw std::invalid_argument("Mistral 5: invalid cache capacity");
    StateLayout result{};
    result.capacity = capacity;
    result.blocks.resize(cfg.blocks.size());
    LayoutBuilder layout;
    auto history = [&](int channels) {
        return layout.add_tensor(DType::BF16, {channels, 3}, 256, "GDP convolution history");
    };
    // Place all resettable state in a single prefix for one asynchronous clear.
    for (std::size_t i = 0; i < cfg.blocks.size(); ++i)
        if (cfg.blocks[i].mixer == Mixer::DeltaProduct)
            result.blocks[i] = DeltaState<TensorRegion>{
                history(3072), history(9216), history(4608),
                layout.add_tensor(DType::FP32, {128, 64, 24}, 256, "GDP state")};
    result.recurrent_bytes = layout.finish(256);
    for (std::size_t i = 0; i < cfg.blocks.size(); ++i)
        if (cfg.blocks[i].mixer == Mixer::Sparse)
            result.blocks[i] = SparseState<TensorRegion>{
                layout.add_tensor(DType::U8, {132, capacity}, 256, "sparse index"),
                layout.add_tensor(DType::U8, {528, capacity}, 256, "sparse KV")};
    result.bytes = layout.finish(256);
    return result;
}

namespace {
// A compact image holds one recurrent prefix, followed by only the live
// sparse rows in block order. The sequence owner supplies the exact length.
template <class F>
std::size_t snapshot_regions(const StateLayout& layout, int committed, F emit) {
    if (committed < 1 || committed > layout.capacity)
        throw std::invalid_argument("Mistral 5: invalid snapshot length");
    std::size_t cursor = 0;
    const auto append  = [&](std::size_t offset, std::size_t bytes) {
        if (bytes) emit(offset, cursor, bytes);
        cursor += bytes;
    };
    append(0, layout.recurrent_bytes);
    for (const auto& block : layout.blocks)
        if (const auto* sparse = std::get_if<SparseState<TensorRegion>>(&block))
            for (const auto* rows : {&sparse->index, &sparse->kv})
                append(rows->region.offset, rows->region.bytes / layout.capacity * committed);
    return cursor;
}

void validate_snapshot(const StateLayout& layout, int committed, ConstMemorySpan state,
                       ConstMemorySpan image, CudaExecutionView exec) {
    if (state.device != exec.device() || state.bytes < layout.bytes ||
        image.bytes != layout.snapshot_bytes(committed))
        throw std::invalid_argument("Mistral 5: snapshot extent or state device mismatch");
    if (state.device == image.device) {
        const auto a = reinterpret_cast<std::uintptr_t>(state.data);
        const auto b = reinterpret_cast<std::uintptr_t>(image.data);
        if (a <= b ? b - a < layout.bytes : a - b < image.bytes)
            throw std::invalid_argument("Mistral 5: snapshot overlaps live state");
    }
}
} // namespace

std::size_t StateLayout::snapshot_bytes(int committed) const {
    return snapshot_regions(*this, committed, [](auto, auto, auto) {});
}

void StateLayout::save(int committed, ConstMemorySpan state, MemorySpan image,
                       CudaExecutionView exec) const {
    validate_snapshot(*this, committed, state, image, exec);
    snapshot_regions(*this, committed, [&](auto live, auto packed, auto n) {
        copy_bytes_async(image.subspan(packed, n), state.subspan(live, n), exec);
    });
}

void StateLayout::restore(int committed, ConstMemorySpan image, MemorySpan state,
                          CudaExecutionView exec) const {
    validate_snapshot(*this, committed, state, image, exec);
    snapshot_regions(*this, committed, [&](auto live, auto packed, auto n) {
        copy_bytes_async(state.subspan(live, n), image.subspan(packed, n), exec);
    });
}

AttentionState<Tensor> StateLayout::bind(std::size_t block, MemorySpan backing) const {
    if (backing.bytes < bytes) throw std::invalid_argument("Mistral 5: insufficient state backing");
    const auto& layout = blocks.at(block);
    if (auto* d = std::get_if<DeltaState<TensorRegion>>(&layout))
        return DeltaState<Tensor>{d->q.bind(backing), d->k.bind(backing), d->v.bind(backing),
                                  d->recurrent.bind(backing)};
    const auto& s = std::get<SparseState<TensorRegion>>(layout);
    return SparseState<Tensor>{s.index.bind(backing), s.kv.bind(backing)};
}
} // namespace ninfer::models::mistral5
