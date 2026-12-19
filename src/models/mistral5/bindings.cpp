#include "models/mistral5/attention.h"
#include "models/common/bindings.h"

namespace ninfer::models::mistral5 {

AttentionIds bind_attention(Bindings& b, const Block& block) {
    const auto p = "text/layers/" + std::to_string(block.index) + "/attention/";
    auto direct  = [&](const char* key, artifact::Shape shape) {
        return b.direct(p + key, std::move(shape));
    };
    if (block.mixer == Mixer::DeltaProduct) {
        return DeltaWeights<WeightId, WeightId>{
            direct("wq/weight", {3072, 3072}),    direct("wk/weight", {9216, 3072}),
            direct("wv/weight", {4608, 3072}),    direct("w_beta/weight", {72, 3072}),
            direct("w_decay/weight", {24, 3072}), direct("wo_gate/weight", {1536, 3072}),
            direct("wo/weight", {3072, 1536}),    direct("q_conv1d/weight", {4, 3072}),
            direct("k_conv1d/weight", {4, 9216}), direct("v_conv1d/weight", {4, 4608}),
            direct("decay/A_log", {24}),          direct("decay/dt_bias", {24}),
            direct("o_norm/weight", {1536})};
    }
    auto mx = [&](const char* key, artifact::Shape shape) {
        const auto id = b.parameter(p + key, std::move(shape), {"input"}, QType::MXFP8);
        if (b.at(id).uses.front().calibration)
            throw artifact::ArtifactError(p + key + ": unexpected activation calibration");
        return id;
    };
    return SparseWeights<WeightId, WeightId>{mx("wq", {4096, 3072}),
                                             mx("wk", {256, 3072}),
                                             mx("wv", {256, 3072}),
                                             mx("wo", {3072, 4096}),
                                             mx("indexer/wq_b", {512, 3072}),
                                             direct("indexer/wk/weight", {128, 3072}),
                                             direct("indexer/weights_proj/weight", {4, 3072}),
                                             direct("indexer/q_input_norm/weight", {3072}),
                                             direct("indexer/q_input_norm/bias", {3072}),
                                             direct("indexer/k_norm/weight", {128}),
                                             direct("indexer/k_norm/bias", {128})};
}

AttentionWeights resolve_attention(const AttentionIds& ids, std::span<const BoundWeight> params) {
    auto get = [&](WeightId id) -> const BoundWeight& {
        if (id.index >= params.size())
            throw std::out_of_range("Mistral 5: attention parameter index");
        return params[id.index];
    };
    auto w = [&](WeightId id) { return native_weight(get(id).view); };
    auto x = [&](WeightId id) { return parameter_tensor(get(id)); };
    if (auto* d = std::get_if<DeltaWeights<WeightId, WeightId>>(&ids)) {
        return DeltaWeights<Weight, Tensor>{w(d->q),      w(d->k),      w(d->v),     w(d->beta),
                                            w(d->decay),  w(d->gate),   w(d->out),   x(d->q_conv),
                                            x(d->k_conv), x(d->v_conv), x(d->a_log), x(d->dt_bias),
                                            x(d->gain)};
    }
    const auto& s = std::get<SparseWeights<WeightId, WeightId>>(ids);
    return SparseWeights<Weight, Tensor>{w(s.q),
                                         w(s.k),
                                         w(s.v),
                                         w(s.out),
                                         w(s.index_q),
                                         w(s.index_k),
                                         w(s.index_weight),
                                         x(s.q_gain),
                                         x(s.q_bias),
                                         x(s.k_gain),
                                         x(s.k_bias)};
}
} // namespace ninfer::models::mistral5
