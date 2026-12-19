#include "models/mistral5/state.h"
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
