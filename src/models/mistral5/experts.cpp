#include "models/mistral5/experts.h"
#include "core/transfer.h"
#include <algorithm>

namespace ninfer::models::mistral5 {
ExpertPlan plan_experts(std::span<const ExpertBankCacheSpec> banks, int max_tokens,
                        std::span<const ExpertKey> fixed) {
    if (max_tokens < 1) throw std::invalid_argument("Mistral 5: empty expert window");
    ExpertPlan plan{describe_expert_cache(banks, {})};
    const std::size_t routes = std::size_t(max_tokens) * 10;
    std::vector<std::bitset<512>> seen(banks.size());
    LayoutBuilder pool;
    for (const auto key : fixed) {
        const auto i = key.bank.index;
        if (i >= banks.size() || banks[i].resident || key.expert >= 512 || seen[i].test(key.expert))
            throw std::invalid_argument("Mistral 5: invalid or duplicate fixed host expert");
        seen[i].set(key.expert);
        const auto slot = pool.add(plan.cache.banks[i].entry_bytes, 256, "fixed expert");
        plan.fixed.push_back({key, slot.offset});
    }
    plan.cache.config.fixed_bytes = pool.finish(256);
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto& bank = plan.cache.banks[i];
        if (bank.count != 512) throw std::invalid_argument("Mistral 5: invalid expert count");
        if (bank.resident) continue;
        plan.route_bytes  = routes * sizeof(int);
        auto layer        = pool.scope();
        const auto misses = std::min(routes, bank.count - seen[i].count());
        if (misses) (void)pool.add(misses * bank.entry_bytes, 256, "expert miss window");
    }
    plan.cache.config.capacity_bytes = pool.finish(256);
    return plan;
}

ExpertSchedule::ExpertSchedule(std::span<const ExpertBankSource> sources, const ExpertPlan& plan,
                               const DeviceContext& ctx)
    : plan_(plan), fixed_(sources.size()), resident_(sources.size()), routes_(plan.route_bytes) {
    if (describe_expert_cache(sources, plan.cache.config) != plan.cache)
        throw std::invalid_argument("Mistral 5: expert placement differs from plan");
    for (std::size_t i = 0; i < sources.size(); ++i)
        if (plan.cache.banks[i].resident)
            resident_[i] = device_expert_bank(sources[i].gate_up, sources[i].down);
    if (plan.cache.entry_count) {
        for (const auto& placement : plan.fixed)
            fixed_.at(placement.key.bank.index).set(placement.key.expert);
        cache_ = std::make_unique<ExpertCache>(sources, plan.cache, ctx, ctx.transfer_view(),
                                               plan.fixed);
        copied_.emplace(ctx);
        keys_.reserve(512);
        placements_.reserve(512);
    }
}

std::uint64_t ExpertSchedule::uploaded_bytes() const noexcept {
    return cache_ ? cache_->uploaded_bytes() : 0;
}

void ExpertSchedule::start(ExpertBankId id, const ops::ExpertRoutes& r, CudaExecutionView exec) {
    if (plan_.cache.banks.at(id.index).resident) return;
    const auto& ids = r.ids;
    if (ids.dtype != DType::I32 || !ids.is_contiguous() || ids.bytes() > routes_.size())
        throw std::invalid_argument("Mistral 5: invalid route readback");
    copy_bytes_async(routes_.span().subspan(0, ids.bytes()), {ids.data, ids.bytes(), ids.device},
                     exec);
    copied_->record(exec.stream());
}

void ExpertSchedule::finish(ExpertBankId id, const ops::RoutedRelu2Profile& p,
                            const ops::ExpertRoutes& r, const Tensor& latent, Tensor& sum,
                            MemoryArena& arena, CudaExecutionView exec) {
    const auto& layout = plan_.cache.banks.at(id.index);
    if (layout.resident)
        return ops::routed_relu2(latent, p, resident_[id.index], r, sum, arena, exec);

    copied_->synchronize();
    std::bitset<512> selected;
    const auto* ids = static_cast<const int*>(routes_.data());
    for (std::int64_t i = 0; i < r.ids.numel(); ++i) selected.set(ids[i]);
    keys_.clear();
    placements_.clear();
    for (unsigned e = 0; e < layout.count; ++e) {
        if (!selected[e]) continue;
        keys_.push_back({id, e});
        if (!fixed_[id.index][e])
            placements_.push_back({keys_.back(), placements_.size() * layout.entry_bytes});
    }
    const auto& cfg = plan_.cache.config;
    if (!placements_.empty())
        cache_->replace({cfg.fixed_bytes, cfg.capacity_bytes - cfg.fixed_bytes, 256}, placements_);
    cache_->prepare({keys_});
    for (;;) {
        const auto progress = cache_->progress();
        if (progress.required_published) break;
        if (progress.waiting_for_uploads) cache_->wait_for_progress();
    }
    auto use = cache_->acquire(keys_, exec);
    while (!use) {
        cache_->wait_for_progress();
        use = cache_->acquire(keys_, exec);
    }
    try {
        ops::routed_relu2(latent, p, cache_->view(id), r, sum, arena, exec);
    } catch (...) {
        try {
            cache_->release(*use, exec);
        } catch (...) {}
        throw;
    }
    cache_->release(*use, exec);
}
} // namespace ninfer::models::mistral5
