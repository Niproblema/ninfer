#pragma once

#include "core/buffer.h"
#include "core/expert_cache.h"
#include "ninfer/ops/moe.h"

namespace ninfer::models::mistral5 {

// Each host bank can select at most min(E, K*T) distinct experts. One upload
// window is shared by successive layers. Resident banks bypass the window.
struct ExpertPlan {
    ExpertCacheRequirements cache;
    std::size_t route_bytes = 0;
};

[[nodiscard]] ExpertPlan plan_experts(std::span<const ExpertBankCacheSpec>, int max_tokens);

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
    std::vector<ExpertBankDeviceView> resident_;
    std::unique_ptr<ExpertCache> cache_;
    PinnedHostBuffer routes_;
    std::optional<CudaCompletionEvent> copied_;
    std::vector<ExpertKey> keys_;
    std::vector<ExpertPlacement> placements_;
};
} // namespace ninfer::models::mistral5
