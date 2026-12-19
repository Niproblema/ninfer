#pragma once

#include "models/common/bindings.h"
#include "models/common/moe/weights.h"
#include "models/mistral5/text.h"
#include "core/expert_cache.h"

namespace ninfer::models::mistral5 {

// Single-device placement. The reader must outlive the plan. Host banks keep
// their encoded planes in registered storage for the lifetime of the shard.
struct TextLoadPlan {
    Config config;
    TextIds ids;
    std::vector<PendingWeight> parameters;
    std::vector<Device> devices;
    std::vector<moe::BankDescription> banks;
    std::vector<Device> bank_devices;
    std::vector<ExpertBankCacheSpec> specs;
    artifact::MaterializationPlan storage;
};

struct TextShard {
    Config config;
    std::vector<ExpertBankCacheSpec> specs;
    artifact::MaterializedArtifact backing;
    TextWeights weights;
    std::vector<ExpertBankSource> sources;
};

[[nodiscard]] TextLoadPlan plan_text_load(const artifact::Reader&, Device, int resident_banks);
void place_text_banks(TextLoadPlan&, int resident_banks);
[[nodiscard]] TextShard load_text(TextLoadPlan&&, CudaExecutionView transfer,
                                  const StartupObserver* observer = nullptr);
} // namespace ninfer::models::mistral5
