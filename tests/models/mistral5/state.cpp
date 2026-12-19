#include "models/registry.h"
#include "models/mistral5/attention.h"
#include "models/mistral5/workspace.h"
#include "ninfer/ops/sparse_mqa.h"
#include "core/buffer.h"
#include <fstream>
#include <iostream>

using namespace ninfer;
using namespace ninfer::models::mistral5;

namespace {
artifact::Json fixture() {
    return artifact::Json::parse(R"({
        "dim":3072,"n_heads":16,"n_kv_heads":1,"head_dim":256,"hidden_dim":12288,
        "max_position_embeddings":1048576,"nope":"nope","ssmax_scaling":false,
        "layer_naming_convention":"megatron","ffn_type":"squared_relu","norm_eps":1e-5,
        "squared_relu_tanh_clamp_scale":16,"vocab_size":262144,"tied_embeddings":false,
        "unemb_logits_in_fp32":true,
        "n_layers":7,"hybrid_layer_pattern":"M-M*EME",
        "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,
               "num_householder":3,"conv_kernel_size":4,"output_gate":"mamba2",
               "decay":{"activation":"softplus","lower_bound":null}},
        "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"norm_eps":1e-6,
               "ssmax_scaling":false,"fp8_indexer":true,"fp8_kv_cache":true,
               "sharing":"off,off,off,full,off,off,off"},
        "moe":{"num_experts":512,"num_experts_per_tok":10,"num_shared_experts":1,
               "expert_hidden_dim":4096,"expert_latent_dim":768,"expert_latent_rms_norm":true,
               "shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID",
               "use_load_balancing_bias":true,"router_bias_space":"score",
               "num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16},
        "residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,
                   "retention":{"max_forget":0.1}}}
    })");
}

void require(bool ok) {
    if (!ok) throw std::runtime_error("Mistral 5 state check failed");
}

void reject(artifact::Json obj) {
    try {
        (void)parse_config(obj);
    } catch (const artifact::ArtifactError&) { return; }
    throw std::runtime_error("unsupported attention configuration accepted");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        std::ifstream input(argv[1]);
        const auto config = parse_config(artifact::Json::parse(input));
        for (int capacity : {4096, 32768, config.max_context}) {
            const auto plan = plan_state(config, capacity);
            std::cout << plan.blocks.size() << " blocks, " << capacity << " tokens, "
                      << plan.recurrent_bytes << " recurrent bytes, " << plan.bytes
                      << " bytes total\n";
        }
        return 0;
    }
    const auto arch =
        models::resolve_architecture("MistralLarge5ForCausalLM", "mistral_large5_text");
    require(arch == models::Architecture::MistralLarge5 &&
            models::architecture_name(arch) == "MistralLarge5ForCausalLM");
    try {
        (void)models::resolve_architecture("MistralLarge5ForCausalLM", "inkling2_text");
        return 1;
    } catch (const std::invalid_argument&) {}
    const auto c = parse_config(fixture());
    require(c.blocks.size() == 4 && c.blocks[0].ffn_index() == 1 &&
            c.blocks[1].ffn == FeedForward::None && c.blocks[2].mixer == Mixer::Sparse &&
            c.blocks[2].ffn_index() == 3 && c.blocks[3].index == 5);
    for (int count : {1, 3, 16, 17, 64}) {
        for (auto kind : {Mixer::DeltaProduct, Mixer::Sparse}) {
            const auto bytes = attention_workspace_bytes(kind, count, 4097);
            HostBuffer scratch(bytes);
            MemoryArena arena(scratch.span());
            if (kind == Mixer::DeltaProduct) {
                const DeltaBuffers d(arena, count);
                require(d.k.ne[0] == 9216 && d.read.ne[2] == count);
            } else {
                const SparseBuffers s(arena, count);
                require(s.packed.ne[1] == 4 * count && s.ids.ne[0] == 2048);
                (void)arena.alloc_bytes(ops::sparse_index_workspace_capacity_bytes(count, 4097));
            }
            require(bytes - arena.used() < 256);
        }
    }
    const auto layout = plan_state(c, 129);
    require(layout.recurrent_bytes == 3 * 887808);
    for (int count : {1, 3, 129})
        require(layout.snapshot_bytes(count) == layout.recurrent_bytes + count * 660);
    for (int count : {0, -1, 130}) {
        try {
            (void)layout.snapshot_bytes(count);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    HostBuffer storage(layout.bytes);
    const auto delta  = std::get<DeltaState<Tensor>>(layout.bind(3, storage.span()));
    const auto sparse = std::get<SparseState<Tensor>>(layout.bind(2, storage.span()));
    require(delta.q.ne[0] == 3072 && delta.v.ne[0] == 4608 && delta.k.ne[0] == 9216 &&
            delta.recurrent.bytes() == 128 * 64 * 24 * 4 && delta.recurrent.dtype == DType::FP32);
    require(sparse.index.data == static_cast<std::byte*>(storage.data()) + layout.recurrent_bytes &&
            sparse.index.ne[1] == 129 && sparse.kv.ne[0] == 528 &&
            sparse.kv.data >= static_cast<std::byte*>(sparse.index.data) + sparse.index.bytes());
    require(plan_state(c, c.max_context).bytes == layout.recurrent_bytes + 660ULL * c.max_context);
    try {
        (void)layout.bind(0, storage.span().subspan(0, layout.bytes - 1));
        return 1;
    } catch (const std::invalid_argument&) {}
    try {
        (void)plan_state(c, c.max_context + 1);
        return 1;
    } catch (const std::invalid_argument&) {}
    auto bad                      = fixture();
    bad["gdp"]["num_householder"] = 1;
    reject(bad);
    bad                   = fixture();
    bad["dsa"]["sharing"] = "off";
    reject(bad);
    bad                             = fixture();
    bad["moe"]["router_bias_space"] = "logit";
    reject(bad);
    bad                         = fixture();
    bad["hybrid_layer_pattern"] = "M-E*EME";
    reject(bad);
    bad             = fixture();
    bad["norm_eps"] = 0;
    reject(bad);
    bad                         = fixture();
    bad["unemb_logits_in_fp32"] = false;
    reject(bad);
    bad                      = fixture();
    bad["dsa"]["match_nope"] = false;
    reject(bad);
    bad = fixture();
    for (const auto* key :
         {"fp8_indexer_q_amax_floor", "fp8_indexer_k_amax_floor", "fp8_kv_cache_scale_floor"}) {
        bad["dsa"][key] = 0.0;
        (void)parse_config(bad);
        bad["dsa"][key] = 1.e-10;
        reject(bad);
        bad = fixture();
    }
    bad["dsa"].erase("fp8_indexer");
    reject(bad);
    return 0;
}
