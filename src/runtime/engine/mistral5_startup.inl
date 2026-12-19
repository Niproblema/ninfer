#pragma once
#include "runtime/engine/startup.h"
#include "runtime/engine/startup.inl"

namespace ninfer::runtime::detail {

inline ConstructedModel build_mistral5(const artifact::Reader& reader, EngineOptions& options,
                                       std::chrono::steady_clock::time_point start) {
    namespace model = models::mistral5;
    using Types     = model::RuntimeTypes;
    model::validate_scoring_options(options);
    StartupPhaseScope init(options.startup_observer, StartupPhase::CudaInitialize);
    auto device = std::make_unique<DeviceContext>(options.device);
    init.complete();

    StartupPhaseScope tokenize(options.startup_observer, StartupPhase::FrontendInitialize);
    model::Frontend frontend(reader, options.max_context);
    tokenize.complete();

    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    const auto initial = device_memory_snapshot(device->device());
    StartupMemoryBudget budget(initial, device_budget(initial.available_bytes()),
                               options.memory_headroom_bytes, 0);
    const auto available = budget.planning_available(initial);
    auto planned = model::plan_scoring(reader, device->device(), int(options.max_context),
                                       int(options.prefill_chunk ? options.prefill_chunk : 1024),
                                       available, budget.available_host(initial));
    const auto layout = std::make_shared<const model::ScoreLayout>(std::move(planned.execution));
    options.prefill_chunk = layout->chunk;
    if (options.context_capacity.mode == ContextCapacityMode::Explicit &&
        options.context_capacity.explicit_bytes < layout->state.bytes)
        throw ContextBudgetError("Mistral 5: context allowance cannot hold the scoring state");
    auto definition = std::make_shared<const model::Config>(planned.load.config);
    std::set<std::string> formats;
    for (const auto& weight : planned.load.parameters)
        for (const auto& part : weight.reference.binding.parts)
            formats.emplace(artifact::format_name(reader.geometry(part.object).format));
    binding.complete();

    auto shard = std::make_unique<model::TextShard>(model::load_text(
        std::move(planned.load), device->transfer_view(), &options.startup_observer));
    device->synchronize();
    const auto after_weights = device_memory_snapshot(device->device());
    const auto& weights      = shard->backing.stats();
    LoadSummary load;
    load.architecture = models::architecture_name(models::Architecture::MistralLarge5);
    load.model_name   = options.artifact_path.stem().string();
    load.weight_formats.assign(formats.begin(), formats.end());
    load.artifact_bytes_read    = reader.payload_read_bytes();
    load.host_to_device_bytes   = weights.h2d_bytes;
    load.upload_seconds         = weights.upload_seconds;
    load.max_rank_staging_bytes = weights.peak_staging_bytes;
    load.device_object_count    = weights.device_object_count;
    load.host_object_count      = weights.host_object_count;
    load.cuda_sync_mode         = device->sync_mode();

    StartupPhaseScope phase(options.startup_observer, StartupPhase::ProgramInitialize);
    auto rank     = std::make_unique<RankModelInstance<Types>>(std::move(shard), layout);
    rank->program = std::make_unique<model::RankProgram>(rank->parameters, *device,
                                                         options.observability.gpu_timing);
    device->synchronize();
    const auto ready = device_memory_snapshot(device->device());
    if (!budget.fits(ready))
        throw DeviceAllocationError("Mistral 5: scoring startup exceeded device budget",
                                    budget.shortfall(ready));

    StartupMemorySummary memory;
    memory.device_budget_bytes = budget.limit();
    memory.startup_retained_bytes =
        budget.retained(after_weights, layout->memory.device_weights_bytes);
    auto& capacity                   = memory.context_capacities.emplace_back();
    capacity.mode                    = options.context_capacity.mode;
    capacity.token_capacity_estimate = options.max_context;
    capacity.block_bytes = capacity.minimum_device_bytes = capacity.device_bytes =
        layout->state.bytes;
    capacity.runtime_reservation_bytes = capacity.minimum_runtime_reservation_bytes =
        layout->memory.device_bytes() - layout->memory.device_weights_bytes;
    capacity.available_after_weights_bytes   = after_weights.available_bytes();
    capacity.available_after_startup_bytes   = ready.available_bytes();
    capacity.planned_slack_bytes             = available - layout->memory.device_bytes();
    auto& report                             = memory.rank_budgets.emplace_back();
    report.limit_bytes                       = budget.limit();
    report.runtime_reservation_bytes         = capacity.runtime_reservation_bytes;
    report.minimum_runtime_reservation_bytes = capacity.minimum_runtime_reservation_bytes;
    report.context_capacity_bytes            = capacity.device_bytes;
    report.minimum_context_capacity_bytes    = capacity.minimum_device_bytes;
    report.headroom_bytes                    = budget.headroom();
    report.available_after_weights_bytes     = capacity.available_after_weights_bytes;
    report.available_after_startup_bytes     = capacity.available_after_startup_bytes;
    report.planned_slack_bytes               = capacity.planned_slack_bytes;
    report.retained_bytes                    = memory.startup_retained_bytes;

    auto worker = std::make_unique<RankWorker<Types>>(std::move(device), std::move(rank));
    auto executor =
        std::make_unique<LocalExecutor<Types>>(std::move(worker), next_session_epoch(), 1);
    auto inference = std::make_unique<InferenceInstance<Types>>(
        std::move(definition), std::move(frontend), std::move(executor),
        model::PreparedSession{layout->chunk, layout->state.bytes}, std::move(memory));
    load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    phase.complete();
    return {std::move(inference), std::move(load), {}};
}

} // namespace ninfer::runtime::detail
