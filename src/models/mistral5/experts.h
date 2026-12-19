#pragma once

#include "core/buffer.h"
#include "core/expert_cache.h"
#include "ninfer/ops/moe.h"
#include <bitset>

namespace ninfer::models::mistral5 {

// Selected host experts have permanent slots, populated on first use. Successive
// layers share a miss window for at most min(E - fixed_in_bank, K*T) entries.
// Fully resident banks bypass both regions.
struct ExpertPlan {
    ExpertCacheRequirements cache;
    std::vector<ExpertPlacement> fixed;
    std::size_t route_bytes = 0;
};

[[nodiscard]] ExpertPlan plan_experts(std::span<const ExpertBankCacheSpec>, int max_tokens,
                                      std::span<const ExpertKey> fixed = {});

// Single compute stream, one in-flight route readback. The shard owns the source
// planes and registrations. Call start after routing and finish after submitting
// independent mixer/shared work. On failure drain the stream before destruction.
class ExpertSchedule {
public:
    ExpertSchedule(std::span<const ExpertBankSource>, const ExpertPlan&, const DeviceContext&);
    void start(ExpertBankId, const ops::ExpertRoutes&, CudaExecutionView);
    void finish(ExpertBankId, const ops::RoutedRelu2Profile&, const ops::ExpertRoutes&,
                const Tensor& latent, Tensor& sum, MemoryArena&, CudaExecutionView);
    [[nodiscard]] std::uint64_t uploaded_bytes() const noexcept;

private:
    ExpertPlan plan_;
    std::vector<std::bitset<512>> fixed_;
    std::vector<ExpertBankDeviceView> resident_;
    std::unique_ptr<ExpertCache> cache_;
    PinnedHostBuffer routes_;
    std::optional<CudaCompletionEvent> copied_;
    std::vector<ExpertKey> keys_;
    std::vector<ExpertPlacement> placements_;
};
} // namespace ninfer::models::mistral5
