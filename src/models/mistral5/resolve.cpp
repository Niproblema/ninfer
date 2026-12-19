#include "models/mistral5/text.h"

namespace ninfer::models::mistral5 {
TextWeights resolve_text(const TextIds& ids, std::span<const BoundWeight> params) {
    auto get = [&](WeightId id) -> const BoundWeight& {
        if (id.index >= params.size()) throw std::out_of_range("Mistral 5: parameter index");
        return params[id.index];
    };
    auto x          = [&](WeightId id) { return parameter_tensor(get(id)); };
    auto w          = [&](WeightId id) { return native_weight(get(id).view); };
    auto connection = [&](const ConnectionIds& c) {
        return Connection{x(c.gain), x(c.read), x(c.write), x(c.retention)};
    };
    TextWeights out{w(ids.embedding), {}, x(ids.readout), x(ids.norm), w(ids.output)};
    std::uint32_t bank = 0;
    for (const auto& block : ids.blocks) {
        BlockWeights b{
            connection(block.connection), resolve_attention(block.attention, params), {}};
        if (block.ffn) {
            const auto& f = *block.ffn;
            b.ffn         = FeedForwardWeights{connection(f.connection), w(f.w1), w(f.w2), {}};
            if (f.experts) {
                const auto& e  = *f.experts;
                b.ffn->experts = ExpertWeights{x(e.shortcut_read), x(e.shortcut_gain),
                                               w(e.gate),          x(e.bias),
                                               w(e.down),          w(e.up),
                                               x(e.norm),          {bank++}};
            }
        }
        out.blocks.push_back(std::move(b));
    }
    return out;
}
} // namespace ninfer::models::mistral5
