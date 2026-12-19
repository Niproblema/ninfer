#pragma once
#include "models/mistral5/scoring.h"
#include "runtime/executor/contract.h"
#include "runtime/observability/gpu_timing.h"

namespace ninfer::models::mistral5 {

// Each window borrows its input and the final lookahead label through start.
// Columns before first_column still participate in the recurrent forward pass.
struct ScoreWork {
    std::span<const TokenId> tokens;
    int prefix, first_column;

    int columns() const { return int(tokens.size()) - 1; }
};

struct ExecutionTypes {
    using Work   = ScoreWork;
    using Result = std::vector<float>;

    struct Commit {};

    static ExecutionWork describe_work(const Work& work) {
        const auto n = std::uint64_t(work.columns());
        return {ExecutionKind::Score, 1, n, n};
    }
};

struct Parameters {
    const TextShard& shard;
    std::shared_ptr<const ScoreLayout> layout;
};

// One in-flight scoring frame. Discard invalidates the entire sequence.
// Only a fresh prefix of length zero may start after a discard.
class RankProgram {
public:
    RankProgram(const Parameters&, DeviceContext&, bool gpu_timing);
    ~RankProgram();

    static constexpr runtime::ExecutionCapacity capacity() { return {1, 0}; }

    void validate_work(const ScoreWork&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void prepare_commit(runtime::ExecutionTicket, ExecutionTypes::Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, ExecutionTypes::Commit);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void drain();
    RankMemoryUsage observe_resources() const;
    void reset_measurement_peaks() noexcept;

private:
    enum class Phase { Idle, Running, Result, Retiring };
    const TextShard& shard_;
    const ScoreLayout& plan_;
    DeviceContext& device_;
    ExpertSchedule experts_;
    DeviceBuffer frame_, state_, storage_;
    PinnedHostBuffer staging_;
    MemoryArena workspace_;
    CudaCompletionEvent ready_;
    runtime::ExecutionGpuTimer timer_;
    Phase phase_ = Phase::Idle;
    runtime::ExecutionTicket ticket_;
    runtime::CommandSequence command_;
    int committed_ = 0, end_ = 0, target_count_ = 0;
    std::size_t peak_           = 0;
    std::uint64_t upload_start_ = 0;
};
} // namespace ninfer::models::mistral5
