#pragma once
#include "models/mistral5/frontend.h"
#include "models/mistral5/program.h"
#include "models/common/context/directory.h"
#include "runtime/executor/executor.h"

namespace ninfer::models::mistral5 {
struct ScoreComplete {
    std::vector<float> logprobs;
};

struct SessionEvent {
    runtime::ExecutionTicket ticket;
    std::variant<ScoreComplete> result;
};

struct PreparedSession {
    int chunk;
    std::size_t context_bytes;
};

// The score core owns one job. Its public ticket is the first window's
// ticket. Each continuation waits for retirement of the previous frame.
class Session {
public:
    Session(PreparedSession plan, runtime::Executor<ExecutionTypes>& executor)
        : plan_(plan), executor_(executor) {}

    std::optional<runtime::ExecutionTicket> start_score(PreparedPrompt&&,
                                                        std::uint32_t first_target);
    std::optional<SessionEvent> poll();
    void fail_all_cleanup() noexcept;

    bool has_context_operation() const noexcept { return job_.has_value(); }

    context::ContextUsage physical_usage() const;

    std::span<const runtime::KvPoolDescriptor> kv_pools() const noexcept { return {}; }

    std::vector<PlacementDescriptor> placement_descriptions() const { return {{0, {0}}}; }
private:
    struct Job {
        std::vector<TokenId> tokens;
        std::vector<float> scores;
        int first, prefix = 0, end = 0;
        runtime::ExecutionTicket original, current;
        std::optional<runtime::CommitReceipt> commit;
    };

    void submit(runtime::ExecutionReservation);
    PreparedSession plan_;
    runtime::Executor<ExecutionTypes>& executor_;
    std::optional<Job> job_;
    bool used_ = false;
};
} // namespace ninfer::models::mistral5
