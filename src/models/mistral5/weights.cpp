#include "models/mistral5/weights.h"
#include "models/common/bindings.h"

namespace ninfer::models::mistral5 {
namespace {
std::string prefix(int index) { return "text/layers/" + std::to_string(index) + "/"; }

ConnectionIds connection(Bindings& b, const std::string& p) {
    return {b.direct(p + "_norm/weight", {3072}),
            b.direct(p + "_connection/reader/read_logit", {3}),
            b.direct(p + "_connection/writer/write_logit", {3}),
            b.direct(p + "_connection/writer/discount/retention_logit", {3})};
}

FeedForwardIds feed_forward(Bindings& b, TextIds& text, const Block& block) {
    const auto p = prefix(block.ffn_index());
    auto matrix  = [&](const std::string& name, artifact::Shape dims, QType type) {
        const auto id = b.parameter(p + name, std::move(dims), {"input"}, type);
        if (b.at(id).uses.front().calibration)
            throw artifact::ArtifactError(p + name + ": unexpected activation calibration");
        return id;
    };
    FeedForwardIds ff{};
    ff.connection = connection(b, p + "ffn");
    if (block.ffn == FeedForward::Dense) {
        ff.w1 = matrix("ffn/ffn/w1", {12288, 3072}, QType::MXFP8);
        ff.w2 = matrix("ffn/ffn/w2", {3072, 12288}, QType::MXFP8);
    } else {
        ff.experts = ExpertIds{b.direct(p + "shortcut_moe_reader/read_logit", {3}),
                               b.direct(p + "shortcut_moe_pre_norm/weight", {3072}),
                               b.direct(p + "gate/weight", {512, 3072}),
                               b.direct(p + "router_biases", {512}, QType::FP32),
                               b.direct(p + "routed_expert_down_proj/weight", {768, 3072}),
                               b.direct(p + "routed_expert_up_proj/weight", {3072, 768}),
                               b.direct(p + "routed_expert_norm/weight", {768}),
                               {static_cast<std::uint32_t>(text.banks.size())}};
        text.banks.push_back({matrix("experts/w1", {512, 4096, 768}, QType::MXFP4),
                              matrix("experts/w2", {512, 768, 4096}, QType::MXFP4)});
        ff.w1 = matrix("shared_experts/w1", {4096, 3072}, QType::MXFP8);
        ff.w2 = matrix("shared_experts/w2", {3072, 4096}, QType::MXFP8);
    }
    return ff;
}
} // namespace

TextIds bind_text(Bindings& b, const Config& config) {
    TextIds text;
    text.embedding = b.direct("text/tok_embeddings/weight", {262144, 3072});
    for (const auto& block : config.blocks) {
        BlockIds ids{
            connection(b, prefix(block.index) + "attention"), bind_attention(b, block), {}};
        if (block.ffn != FeedForward::None) ids.ffn = feed_forward(b, text, block);
        text.blocks.push_back(std::move(ids));
    }
    text.readout = b.direct("text/wide_residual_readout/read_logit", {3});
    text.norm    = b.direct("text/norm/weight", {3072});
    text.output  = b.direct("text/output/weight", {262144, 3072});
    return text;
}
} // namespace ninfer::models::mistral5
