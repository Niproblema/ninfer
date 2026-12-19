#include "models/mistral5/scoring.h"
#include <algorithm>
#include <climits>

namespace ninfer::models::mistral5 {

void validate_scoring_options(const EngineOptions& options) {
    if (options.purpose != EnginePurpose::CausalScoring)
        throw std::invalid_argument("Mistral 5: generation is unavailable");
    if (options.deployment)
        throw std::invalid_argument("Mistral 5: scoring requires a local device");
    if (options.max_context < 2 || options.max_context > INT_MAX || options.prefill_chunk > INT_MAX)
        throw std::invalid_argument("Mistral 5: invalid scoring dimensions");
    if (options.linear_state_dtype != LinearStateDType::Float32)
        throw std::invalid_argument("Mistral 5: recurrent state requires FP32");
    // Sparse MQA owns its packed rows. No generic KV pool participates.
    if (options.kv_cache != KvCacheStorage::BFloat16 ||
        options.swa_kv_cache != KvCacheStorage::BFloat16)
        throw std::invalid_argument("Mistral 5: generic KV overrides do not apply to sparse MQA");
    if (options.moe.expert_priority || options.moe.cpu_workers)
        throw std::invalid_argument("Mistral 5: custom MoE placement is unavailable");
    if (!options.chat_template_path.empty())
        throw std::invalid_argument("Mistral 5: scoring does not use a chat template");
}

ScoreLayout plan_score_layout(const TextLoadPlan& load, int context, int chunk) {
    if (context < 2 || context > load.config.max_context || chunk <= 0)
        throw std::invalid_argument("Mistral 5: invalid scoring extent");

    ScoreLayout out{};
    // Only the first N-1 tokens need hidden states for N-token causal scoring.
    out.chunk   = std::min(context - 1, chunk);
    out.state   = plan_state(load.config, context - 1);
    out.experts = plan_experts(load.specs, out.chunk);
    LayoutBuilder device, host;
    out.ids      = device.add_tensor(DType::I32, {out.chunk + 1}, 256, "scoring tokens");
    out.hidden   = device.add_tensor(DType::BF16, {3072, out.chunk}, 256, "scoring hidden");
    out.logprobs = device.add_tensor(DType::FP32, {out.chunk}, 256, "target log probabilities");
    out.host_ids = host.add(out.ids.region.bytes, alignof(TokenId), "token staging");
    out.host_logprobs = host.add(out.logprobs.region.bytes, alignof(float), "result staging");

    auto& memory                    = out.memory;
    memory.device_weights_bytes     = load.storage.device_capacity_bytes;
    memory.host_weights_bytes       = load.storage.host_capacity_bytes;
    memory.registered_weights_bytes = load.storage.registered_host_bytes;
    memory.persistent_device_bytes  = device.finish(256);
    memory.io_pinned_bytes          = host.finish();
    memory.context_device_bytes     = out.state.bytes;
    const auto& cache               = out.experts.cache;
    memory.expert_device_bytes =
        cache.config.capacity_bytes + cache.offset_bytes + cache.divisor_bytes;
    memory.expert_pinned_bytes = cache.pinned_bytes + out.experts.route_bytes;

    // One FP32 column occupies 1 MiB. The head reuses the mixer's scratch
    // after text_hidden returns, so large chunks do not require a second arena.
    const auto scratch           = text_workspace_bytes(load.config, out.chunk, out.state.capacity);
    constexpr std::size_t column = 262144 * sizeof(float);
    memory.workspace_device_bytes = std::max(scratch, column);
    out.head_columns =
        int(std::min<std::size_t>(out.chunk, memory.workspace_device_bytes / column));
    return out;
}

ScoreStartup plan_scoring(const artifact::Reader& reader, Device device, int context, int chunk,
                          std::size_t device_bytes, std::size_t host_bytes) {
    // Compare complete plans. Moving the last bank to the device removes the
    // upload window, and materialized parents may be shared or padded.
    auto load       = plan_text_load(reader, device, 0);
    const int count = int(load.specs.size());
    for (int n = count; n >= 0; --n) {
        if (count) place_text_banks(load, n);
        auto execution = plan_score_layout(load, context, chunk);
        if (execution.memory.device_bytes() <= device_bytes &&
            execution.memory.host_bytes() <= host_bytes)
            return {std::move(load), std::move(execution)};
    }
    throw std::invalid_argument(
        "Mistral 5: scoring weights, cache and frame exceed available memory");
}
} // namespace ninfer::models::mistral5
