#include "models/mistral5/session.h"
#include <algorithm>

namespace ninfer::models::mistral5 {
std::optional<runtime::ExecutionTicket> Session::start_score(PreparedPrompt&& prompt,
                                                             std::uint32_t first) {
    if (job_) return {};
    if (!first || first >= prompt.tokens.size())
        throw std::invalid_argument("Mistral 5: invalid score range");
    auto frame = executor_.try_reserve(runtime::FrameKind::Compute);
    if (!frame) return {};
    Job job{std::move(prompt.tokens), {}, int(first)};
    job.scores.reserve(job.tokens.size() - first);
    job_.emplace(std::move(job));
    try {
        submit(std::move(*frame));
        job_->original = job_->current;
        used_          = true;
        return job_->original;
    } catch (...) {
        job_.reset();
        throw;
    }
}

void Session::submit(runtime::ExecutionReservation frame) {
    auto& j           = *job_;
    j.end             = std::min(j.prefix + plan_.chunk, int(j.tokens.size()) - 1);
    const auto window = std::span(j.tokens).subspan(j.prefix, j.end - j.prefix + 1);
    const int first   = std::clamp(j.first - 1, j.prefix, j.end);
    j.current         = executor_.submit(std::move(frame), {window, j.prefix, first - j.prefix});
    j.commit.reset();
}

std::optional<SessionEvent> Session::poll() {
    auto event = executor_.poll();
    if (!event) return {};
    if (auto* error = std::get_if<runtime::ExecutionFailed>(&*event))
        throw std::runtime_error(error->message);
    if (!job_) throw std::logic_error("Mistral 5: unexpected score event");
    auto& j = *job_;
    if (auto* result = std::get_if<runtime::ResultReady<ExecutionTypes>>(&*event)) {
        const auto first = std::clamp(j.first - 1, j.prefix, j.end);
        if (j.commit || result->ticket != j.current ||
            result->result.size() != std::size_t(j.end - first))
            throw std::logic_error("Mistral 5: wrong scoring ticket or result extent");
        j.commit = executor_.commit(j.current, {});
        j.scores.insert(j.scores.end(), result->result.begin(), result->result.end());
        return {};
    }
    const auto* retired = std::get_if<runtime::DeviceRetired>(&*event);
    if (!retired || !j.commit || retired->ticket != j.current ||
        retired->command != j.commit->command)
        throw std::logic_error("Mistral 5: out-of-order score retirement");
    j.prefix = j.end;
    if (j.end + 1 < int(j.tokens.size())) {
        auto next = executor_.try_reserve(runtime::FrameKind::Compute);
        if (!next) throw std::logic_error("Mistral 5: retired scoring frame unavailable");
        submit(std::move(*next));
        return {};
    }
    if (j.scores.size() != j.tokens.size() - j.first)
        throw std::logic_error("Mistral 5: incomplete score result");
    SessionEvent complete{j.original, ScoreComplete{std::move(j.scores)}};
    job_.reset();
    return complete;
}

void Session::fail_all_cleanup() noexcept {
    if (job_) {
        try {
            executor_.drain();
        } catch (...) {}
        job_.reset();
    }
}

context::ContextUsage Session::physical_usage() const {
    context::ContextUsage out;
    auto& pool          = out.pools.emplace_back();
    pool.capacity_bytes = pool.block_bytes = plan_.context_bytes;
    pool.peak_occupied_bytes               = used_ ? plan_.context_bytes : 0;
    if (job_) {
        pool.live_bytes = pool.in_use_bytes = plan_.context_bytes;
        out.state_objects                   = 1;
    } else
        pool.assigned_free_bytes = plan_.context_bytes;
    return out;
}
} // namespace ninfer::models::mistral5
