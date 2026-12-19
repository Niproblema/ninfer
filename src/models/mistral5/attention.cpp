#include "models/mistral5/attention.h"
#include "models/mistral5/workspace.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/sparse_mqa.h"

namespace ninfer::models::mistral5 {
namespace {
void delta(const DeltaWeights<Weight, Tensor>& w, DeltaState<Tensor>& state, const Tensor& x,
           Tensor& y, float eps, MemoryArena& arena, CudaExecutionView exec) {
    const int t = x.ne[1];
    DeltaBuffers b(arena, t);
    auto convolve = [&](const Weight& mat, const Tensor& kernel, Tensor& history, Tensor& result) {
        // Reuse a single contiguous projection buffer across Q, K and V.
        Tensor tmp(b.projection.data, b.projection.device, DType::BF16, {result.ne[0], t});
        ops::linear(x, mat, tmp, exec);
        ops::causal_conv1d_silu(tmp, kernel, history, result, exec);
    };
    convolve(w.q, w.q_conv, state.q, b.q);
    convolve(w.k, w.k_conv, state.k, b.k);
    convolve(w.v, w.v_conv, state.v, b.v);
    ops::linear(x, w.beta, b.beta, exec);
    ops::linear(x, w.decay, b.decay, exec);
    ops::linear(x, w.gate, b.gate, exec);
    const ops::DeltaProductInputs inputs{b.q.view({128, 24, t}),
                                         b.k.view({128, 3, 24, t}),
                                         b.v.view({64, 3, 24, t}),
                                         b.beta.view({3, 24, t}),
                                         b.decay,
                                         w.a_log,
                                         w.dt_bias,
                                         b.gate.view({64, 24, t}),
                                         w.gain.view({64, 24})};
    ops::gated_delta_product(inputs, state.recurrent, b.read, eps, exec);
    ops::linear(b.read.view({1536, t}), w.out, y, exec);
}

void sparse(const SparseWeights<Weight, Tensor>& w, SparseState<Tensor>& state, const Tensor& x,
            Tensor& y, float eps, int prefix, MemoryArena& arena, CudaExecutionView exec) {
    const int t = x.ne[1], context = prefix + t;
    auto keys = state.index.slice(1, 0, context), kv = state.kv.slice(1, 0, context);
    auto new_keys = keys.slice(1, prefix, t), new_kv = kv.slice(1, prefix, t);
    SparseBuffers b(arena, t);
    ops::layer_norm(x, w.q_gain, w.q_bias, eps, b.norm, exec);
    ops::linear(b.norm, w.index_q, b.index_q, exec);
    ops::linear(x, w.index_k, b.index_k, exec);
    ops::linear(x, w.index_weight, b.weights, exec);
    ops::layer_norm(b.index_k, w.k_gain, w.k_bias, eps, b.norm_k, exec);
    ops::pack_sparse_index(b.index_q.view({128, 4 * t}), b.packed, exec);
    ops::pack_sparse_index(b.norm_k, new_keys, exec);
    ops::sparse_index(b.packed, keys, b.weights, b.ids, arena, exec);
    ops::linear(x, w.q, b.q, exec);
    ops::linear(x, w.k, b.k, exec);
    ops::linear(x, w.v, b.v, exec);
    ops::pack_sparse_kv(b.k, b.v, new_kv, exec);
    ops::sparse_mqa(b.q.view({256, 16, t}), kv, b.ids, b.read, exec);
    ops::linear(b.read.view({4096, t}), w.out, y, exec);
}
} // namespace

void attention(const Config& cfg, const AttentionWeights& weights, AttentionState<Tensor>& state,
               int prefix, const Tensor& x, Tensor& y, MemoryArena& workspace,
               CudaExecutionView exec) {
    const int t = x.ne[1];
    if (prefix < 0 || t <= 0 || prefix > cfg.max_context - t || weights.index() != state.index())
        throw std::invalid_argument("Mistral 5: invalid mixer state or context");
    const auto* d = std::get_if<DeltaWeights<Weight, Tensor>>(&weights);
    auto scope    = workspace.scope();
    const auto bytes =
        attention_workspace_bytes(d ? Mixer::DeltaProduct : Mixer::Sparse, t, prefix + t);
    MemoryArena arena(workspace.alloc_bytes(bytes));
    if (d)
        delta(*d, std::get<DeltaState<Tensor>>(state), x, y, cfg.epsilon, arena, exec);
    else
        sparse(std::get<SparseWeights<Weight, Tensor>>(weights),
               std::get<SparseState<Tensor>>(state), x, y, cfg.index_epsilon, prefix, arena, exec);
}
} // namespace ninfer::models::mistral5
