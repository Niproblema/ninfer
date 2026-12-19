#include "models/mistral5/config.h"
#include <cmath>
#include <climits>

namespace ninfer::models::mistral5 {
namespace {
using artifact::Json;
using artifact::ArtifactError;

void expect(const Json& obj, const Json& fields) {
    for (const auto& [key, value] : fields.items())
        if (obj.at(key) != value) throw ArtifactError("Mistral 5: unsupported " + key);
}

float positive(const Json& obj, const char* key) {
    const float value = obj.at(key).get<float>();
    if (!(value > 0.F) || !std::isfinite(value))
        throw ArtifactError(std::string("Mistral 5: invalid ") + key);
    return value;
}
} // namespace

Config parse_config(const Json& text) try {
    expect(text, {{"dim", 3072},
                  {"n_heads", 16},
                  {"n_kv_heads", 1},
                  {"head_dim", 256},
                  {"hidden_dim", 12288},
                  {"nope", "nope"},
                  {"ssmax_scaling", false},
                  {"layer_naming_convention", "megatron"},
                  {"ffn_type", "squared_relu"},
                  {"tied_embeddings", false},
                  {"unemb_logits_in_fp32", true},
                  {"vocab_size", 262144}});
    const auto& g = text.at("gdp");
    expect(g, {{"n_qk_heads", 24},
               {"n_v_heads", 24},
               {"qk_head_dim", 128},
               {"v_head_dim", 64},
               {"conv_kernel_size", 4},
               {"num_householder", 3},
               {"output_gate", "mamba2"}});
    expect(g.at("decay"), {{"activation", "softplus"}, {"lower_bound", nullptr}});
    const auto& d = text.at("dsa");
    expect(d, {{"topk", 2048},
               {"n_heads", 4},
               {"head_dim", 128},
               {"rope_head_dim", 0},
               {"match_nope", true},
               {"fp8_indexer", true},
               {"fp8_kv_cache", true},
               {"ssmax_scaling", false}});
    for (const auto* key :
         {"fp8_indexer_q_amax_floor", "fp8_indexer_k_amax_floor", "fp8_kv_cache_scale_floor"})
        if (d.contains(key) && !d.at(key).is_null() && d.at(key) != 0)
            throw ArtifactError(std::string("Mistral 5: unsupported ") + key);
    const auto& m = text.at("moe");
    expect(m, {{"num_experts", 512},
               {"num_experts_per_tok", 10},
               {"num_shared_experts", 1},
               {"expert_hidden_dim", 4096},
               {"expert_latent_dim", 768},
               {"expert_latent_rms_norm", true},
               {"shortcut_moe_pos1", true},
               {"renorm_strategy", "NORMALIZED_SIGMOID"},
               {"use_load_balancing_bias", true},
               {"router_bias_space", "score"},
               {"num_expert_groups", 1},
               {"num_expert_groups_per_tok", 1}});
    const auto& wide = text.at("residual").at("wide_residual");
    expect(wide, {{"num_residuals", 3}, {"wide_embedding", false}});
    const auto context =
        artifact::require_u64(text.at("max_position_embeddings"), "max_position_embeddings", true);
    if (context > (1 << 20)) throw ArtifactError("Mistral 5: context exceeds attention capacity");
    Config result{{},
                  int(context),
                  positive(text, "norm_eps"),
                  positive(d, "norm_eps"),
                  wide.at("retention").at("max_forget").get<float>(),
                  positive(text, "squared_relu_tanh_clamp_scale"),
                  positive(m, "routed_scale")};
    if (!(result.max_forget >= 0 && result.max_forget <= 1))
        throw ArtifactError("Mistral 5: invalid retention");
    const auto& pattern = text.at("hybrid_layer_pattern").get_ref<const std::string&>();
    const auto count    = artifact::require_u64(text.at("n_layers"), "n_layers", true);
    if (count != pattern.size() || count > INT_MAX)
        throw ArtifactError("Mistral 5: invalid layer count");
    std::string sharing;
    for (int i = 0; i < int(count);) {
        const int index = i;
        const char tag  = pattern[i++];
        if (tag != 'M' && tag != '*')
            throw ArtifactError("Mistral 5: expected mixer at " + std::to_string(index));
        if (index) sharing += ',';
        sharing += tag == '*' ? "full" : "off";
        auto ffn = FeedForward::None;
        if (i < int(count) && (pattern[i] == '-' || pattern[i] == 'E')) {
            ffn = pattern[i++] == '-' ? FeedForward::Dense : FeedForward::Experts;
            sharing += ",off";
        }
        result.blocks.push_back({index, tag == '*' ? Mixer::Sparse : Mixer::DeltaProduct, ffn});
    }
    if (d.at("sharing") != sharing)
        throw ArtifactError("Mistral 5: expected independent sparse indexers");
    return result;
} catch (const Json::exception& e) {
    throw ArtifactError(std::string("Mistral 5 configuration: ") + e.what());
}
} // namespace ninfer::models::mistral5
