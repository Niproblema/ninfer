#include "models/mistral5/scoring.h"
#include <iostream>

using namespace ninfer;
using namespace ninfer::models::mistral5;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Mistral 5: incorrect load plan");
}

template <class F>
void reject(F body) {
    try {
        body();
    } catch (const artifact::ArtifactError&) { return; }
    throw std::runtime_error("Mistral 5: malformed bank accepted");
}
} // namespace

// Optional cold validation of a converted artifact, without allocating weight storage.
int main(int argc, char** argv) {
    if (argc != 2) return 77;
    EngineOptions options;
    options.purpose = EnginePurpose::CausalScoring;
    validate_scoring_options(options);
    const auto unsupported = [&](auto change) {
        auto invalid = options;
        change(invalid);
        try {
            validate_scoring_options(invalid);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Mistral 5: unsupported scoring option accepted");
    };
    unsupported([](auto& o) { o.purpose = EnginePurpose::Generation; });
    unsupported([](auto& o) { o.max_context = 1; });
    unsupported([](auto& o) { o.prefill_chunk = UINT32_MAX; });
    unsupported([](auto& o) { o.linear_state_dtype = LinearStateDType::BFloat16; });
    unsupported([](auto& o) { o.kv_cache = KvCacheStorage::Int8Group64; });
    unsupported([](auto& o) { o.moe.cpu_workers = 4; });
    unsupported([](auto& o) { o.chat_template_path = "unsupported"; });
    unsupported([](auto& o) { o.deployment.emplace(); });
    artifact::Reader reader(argv[1]);
    const auto& d     = reader.directory();
    const auto device = Device::cuda(0);
    const auto plan   = plan_text_load(reader, device, 0);
    std::size_t uses  = 0;
    for (const auto& p : plan.parameters) uses += p.uses.size();
    require(uses == d.uses.size() && plan.parameters.size() == d.bindings.size());
    const int count = int(plan.ids.banks.size());
    require(count > 1 && plan.storage.registered_host_bytes > 0);
    for (int n : {1, count}) {
        const auto mixed = plan_text_load(reader, device, n);
        require(mixed.storage.device_capacity_bytes > plan.storage.device_capacity_bytes);
        require(mixed.storage.registered_host_bytes < plan.storage.registered_host_bytes);
        require((mixed.storage.host_capacity_bytes == 0) == (n == count));
        for (int i = 0; i < count; ++i) {
            require(mixed.specs.at(i).resident == (i < n));
            require(mixed.bank_devices.at(i) == (i < n ? device : Device::cpu()));
        }
    }
    for (int n : {-1, count + 1}) {
        try {
            (void)plan_text_load(reader, device, n);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    const auto streamed = plan_score_layout(plan, 8192, 64);
    require(streamed.chunk == 64 && streamed.state.capacity == 8191 &&
            streamed.memory.workspace_device_bytes >=
                std::size_t(streamed.head_columns) * 1048576 &&
            streamed.head_columns > 0 && streamed.head_columns <= streamed.chunk);
    require(streamed.memory.expert_device_bytes > streamed.experts.cache.config.capacity_bytes &&
            streamed.memory.expert_pinned_bytes > streamed.experts.route_bytes);
    const auto small = plan_score_layout(plan, 2, 128);
    require(small.chunk == 1 && small.head_columns == 1 && small.ids.shape[0] == 2);
    const auto mixed    = plan_score_layout(plan_text_load(reader, device, 1), 8192, 64);
    const auto selected = plan_scoring(reader, device, 8192, 64, mixed.memory.device_bytes(),
                                       mixed.memory.host_bytes());
    require(selected.load.specs[0].resident && !selected.load.specs[1].resident);
    const auto all = plan_scoring(reader, device, 8192, 64, SIZE_MAX, SIZE_MAX);
    require(all.load.specs.back().resident && all.execution.memory.expert_device_bytes == 0 &&
            all.execution.memory.expert_pinned_bytes == 0);
    for (const auto [gpu, host] :
         {std::pair{streamed.memory.device_bytes() - 1, SIZE_MAX},
          std::pair{mixed.memory.device_bytes(), mixed.memory.host_bytes() - 1}}) {
        try {
            (void)plan_scoring(reader, device, 8192, 64, gpu, host);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    const auto typical = plan_scoring(reader, device, 8192, 1024, 30ULL << 30, 48ULL << 30);
    std::cout << "8192 context, 1024 chunk, 30 GiB device offer: "
              << std::count_if(typical.load.specs.begin(), typical.load.specs.end(),
                               [](const auto& bank) { return bank.resident; })
              << " resident, " << typical.execution.memory.device_bytes() << " device bytes, "
              << typical.execution.memory.host_bytes() << " host bytes, "
              << typical.execution.head_columns << " head columns\n";
    // Slice two complete experts out of the parent, preserving distinct matrix strides.
    auto slice = [&](models::WeightId id) {
        auto ref          = plan.parameters.at(id.index).reference;
        const auto width  = ref.shape[1] * ref.shape[2];
        const auto object = ref.binding.parts.front().object;
        ref.shape[0]      = 2;
        ref.binding       = {
            false, {{object, width, 2 * width}, {object, 2 * width, 3 * width}}, 2 * width};
        return ref;
    };
    const auto [a, b] = plan.ids.banks.front();
    auto w1 = slice(a), w2 = slice(b);
    auto describe   = [&] { return models::moe::describe_bank(reader, w1, w2); };
    const auto bank = describe();
    require(bank.gate_up.layout.region.row_begin == 4096 &&
            bank.down.layout.region.row_begin == 768);
    require(bank.gate_up.layout.region.count == 2 && bank.down.layout.region.count == 2);
    ++w2.binding.parts.back().begin;
    reject(describe);
    w2 = slice(b);
    --w1.binding.parts.front().begin;
    --w1.binding.parts.back().end;
    reject(describe);
    w1 = slice(a);
    ++w2.shape[1];
    reject(describe);
    require(reader.payload_read_bytes() == 0);
    std::cout << plan.ids.blocks.size() << " blocks, " << plan.parameters.size() << " parameters, "
              << uses << " uses, " << count << " expert banks\n";
}
