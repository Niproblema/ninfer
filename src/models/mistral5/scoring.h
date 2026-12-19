#pragma once

#include "models/mistral5/load.h"
#include "models/mistral5/experts.h"
#include "ninfer/observability/resources.h"
#include "ninfer/types.h"

namespace ninfer::models::mistral5 {

// A single causal scoring job owns the frame and context until retirement.
// Input storage includes the next target after the last hidden column.
struct ScoreLayout {
    StateLayout state;
    ExpertPlan experts;
    TensorRegion ids, hidden, logprobs;
    LayoutRegion host_ids, host_logprobs;
    int chunk, head_columns;
    MemoryAllocations memory;
};

struct ScoreStartup {
    TextLoadPlan load;
    ScoreLayout execution;
};

void validate_scoring_options(const EngineOptions&);
[[nodiscard]] ScoreLayout plan_score_layout(const TextLoadPlan&, int context, int chunk);
[[nodiscard]] ScoreStartup plan_scoring(const artifact::Reader&, Device, int context, int chunk,
                                        std::size_t device_bytes, std::size_t host_bytes);

} // namespace ninfer::models::mistral5
