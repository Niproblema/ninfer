#include "models/mistral5/session.h"
#include <iostream>

using namespace ninfer;
using namespace ninfer::models::mistral5;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Mistral 5 scoring transaction mismatch");
}

// The fake rank encodes each adjacent token pair in the result. Epoch and
// retirement command checks ensure that a reused frame cannot complete a prior job.
struct Rank : runtime::Executor<ExecutionTypes> {
    Rank() : Executor(1) {}

    runtime::ExecutionPool pool{{1, 0}};
    runtime::ExecutionTicket ticket;
    std::optional<runtime::ExecutionEvent<ExecutionTypes>> pending;
    int submitted = 0, commits = 0, expected_prefix = 0;
    bool stopped = false;

    void bind_to_current_thread() override {}

    runtime::SessionEpoch epoch() const noexcept override { return {3}; }

    runtime::ExecutionCapacity capacity() const noexcept override { return pool.capacity(); }

    std::optional<runtime::ExecutionReservation> try_reserve(runtime::FrameKind kind) override {
        return pool.try_reserve(kind);
    }

    runtime::ExecutionTicket submit(runtime::ExecutionReservation reservation,
                                    ScoreWork w) override {
        require(!pending && !stopped && w.prefix == expected_prefix && w.columns() <= 3);
        ticket = {epoch(), std::uint64_t(++submitted), pool.accept(std::move(reservation))};
        std::vector<float> results;
        for (int i = w.first_column; i < w.columns(); ++i)
            results.push_back(float(100 * w.tokens[i] + w.tokens[i + 1]));
        expected_prefix += w.columns();
        pending = runtime::ResultReady<ExecutionTypes>{ticket, std::move(results), {}};
        return ticket;
    }

    runtime::CommitReceipt commit(runtime::ExecutionTicket t, ExecutionTypes::Commit) override {
        require(!pending && t == ticket);
        runtime::CommandSequence command{std::uint64_t(++commits)};
        pending = runtime::DeviceRetired{ticket, command, {}, {}};
        return {ticket, command};
    }

    std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll() override {
        auto event = std::exchange(pending, {});
        if (event && std::holds_alternative<runtime::DeviceRetired>(*event))
            pool.retire(ticket.frame);
        return event;
    }

    void drain() override {
        stopped = true;
        pool.retire_submitted();
        pending.reset();
    }

    void supply(runtime::ExecutionTicket, runtime::DecisionInput) override { require(false); }

    void discard(runtime::ExecutionTicket) override { require(false); }

    void fail(std::string) override { stopped = true; }

    bool failed() const noexcept override { return stopped; }

    bool has_pending_work() const noexcept override { return pool.busy(); }

    void observe_in_flight(std::vector<ExecutionProgress>&) const override {}

    void measure(runtime::MeasurementCommand) override {}

    void flush() override {}
};
} // namespace

int main() {
    Rank rank;
    Session session({3, 8192}, rank);
    const std::vector<int> ids{9, 3, 7, 1, 6, 8, 2, 5, 4};
    for (unsigned first = 1; first < ids.size(); ++first) {
        rank.expected_prefix = 0;
        const auto ticket    = session.start_score({ids, {}}, first);
        require(ticket && session.has_context_operation() && !session.start_score({ids, {}}, 1));
        require(session.physical_usage().pools[0].live_bytes == 8192);
        for (int i = 0; i < 5; ++i) require(!session.poll());
        auto event = session.poll();
        require(event && event->ticket == *ticket && rank.commits == rank.submitted &&
                !session.has_context_operation() && !rank.has_pending_work());
        const auto& scores = std::get<ScoreComplete>(event->result).logprobs;
        require(scores.size() == ids.size() - first);
        for (std::size_t i = first; i < ids.size(); ++i)
            require(scores[i - first] == 100 * ids[i - 1] + ids[i]);
    }
    for (unsigned first : {0U, 9U}) {
        try {
            (void)session.start_score({ids, {}}, first);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    rank.expected_prefix = 0;
    require(session.start_score({ids, {}}, 2).has_value());
    require(!session.poll());
    auto& retired = std::get<runtime::DeviceRetired>(*rank.pending);
    ++retired.command.value;
    try {
        (void)session.poll();
        return 1;
    } catch (const std::logic_error&) {}
    session.fail_all_cleanup();
    require(rank.stopped && !session.has_context_operation() && !rank.has_pending_work());
    std::cout << "PASS\n";
}
