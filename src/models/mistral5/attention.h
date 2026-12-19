#pragma once
#include "models/common/weights.h"
#include "models/mistral5/state.h"
#include "core/arena.h"
#include "core/device.h"

namespace ninfer::models {
class Bindings;
}

namespace ninfer::models::mistral5 {

template <class Matrix, class Vector>
struct DeltaWeights {
    Matrix q, k, v, beta, decay, gate, out;
    Vector q_conv, k_conv, v_conv, a_log, dt_bias, gain;
};

template <class Matrix, class Vector>
struct SparseWeights {
    Matrix q, k, v, out, index_q, index_k, index_weight;
    Vector q_gain, q_bias, k_gain, k_bias;
};

template <class M, class V>
using MixerWeights     = std::variant<DeltaWeights<M, V>, SparseWeights<M, V>>;
using AttentionIds     = MixerWeights<WeightId, WeightId>;
using AttentionWeights = MixerWeights<Weight, Tensor>;

[[nodiscard]] AttentionIds bind_attention(Bindings&, const Block&);
[[nodiscard]] AttentionWeights resolve_attention(const AttentionIds&, std::span<const BoundWeight>);
[[nodiscard]] std::size_t attention_workspace_bytes(Mixer, int tokens, int context);

// Input is the normalized mixer read [3072,T]. Prefix is the committed length
// before this suffix. State must be reset or restored before a retry after failure.
// Output [3072,T] is the update for the wide residual writer.
void attention(const Config&, const AttentionWeights&, AttentionState<Tensor>&, int prefix,
               const Tensor& input, Tensor& output, MemoryArena&, CudaExecutionView);
} // namespace ninfer::models::mistral5
