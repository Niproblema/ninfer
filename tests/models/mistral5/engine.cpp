#include "ninfer/engine.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace ninfer;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void invalid(Engine& engine, std::vector<TokenId> ids, unsigned first) {
    try {
        (void)engine.score_tokens(std::move(ids), first);
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid score input accepted");
}

void score(Engine& engine, const std::vector<TokenId>& ids, unsigned first) {
    const auto out = engine.score_tokens(ids, first);
    require(out.size() == ids.size() - first, "wrong target count");
    for (float value : out)
        require(std::isfinite(value) && value <= 0, "invalid target log probability");
    const auto nll = -std::accumulate(out.begin(), out.end(), 0.) / out.size();
    std::cout << "tokens=" << ids.size() << " first=" << first << " nll=" << std::setprecision(9)
              << nll << " last=" << out.back() << std::endl;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected an explicit .ninfer path");
    EngineOptions options;
    options.artifact_path            = argv[1];
    options.max_context              = 256;
    options.purpose                  = EnginePurpose::CausalScoring;
    options.prefill_chunk            = 64;
    options.observability.gpu_timing = true;
    Engine engine(options);
    const auto& desc = engine.description();
    require(desc.prefill_chunk == 64 && desc.context_token_capacity_estimate == 256 &&
                desc.context_pools.size() == 1 && desc.ranks.size() == 1,
            "wrong scoring capacity");
    require(!engine.tokenize_text("Hello").empty(), "missing Tekken encoding");
    require(engine.tokenize_text("<s>") != std::vector<TokenId>{1}, "parsed literal BOS");
    invalid(engine, {1, 2}, 0);
    invalid(engine, {1, 2}, 2);
    invalid(engine, {1, -1}, 1);
    invalid(engine, {1, 262144}, 1);
    invalid(engine, std::vector<TokenId>(257, 1), 1);
    const std::vector<TokenId> short_ids{1, 2599, 9056, 1398, 10188, 1460};
    score(engine, short_ids, 1);
    auto ids = engine.tokenize_text(std::string(100, 'a'));
    while (ids.size() < 68) ids.insert(ids.end(), short_ids.begin(), short_ids.end());
    ids.resize(68);
    score(engine, ids, 64);
    score(engine, ids, 67);
    score(engine, {1, 2599}, 1);
    score(engine, short_ids, 1);
    const auto snapshot = engine.snapshot();
    require(snapshot.ranks.size() == 1 && snapshot.in_flight.empty() &&
                snapshot.runtime.state_objects == 0 && snapshot.scoring.completed_jobs == 5 &&
                snapshot.scoring.scored_tokens == 16 && !snapshot.scoring.active_jobs &&
                !snapshot.scoring.failed_jobs,
            "incomplete scoring publication");
    const auto& memory = snapshot.ranks.front().memory;
    require(memory.allocations.context_device_bytes == desc.context_pools.front().capacity_bytes &&
                memory.experts.has_value(),
            "wrong rank accounting");
    std::cout << "planned device=" << memory.allocations.device_bytes()
              << " host=" << memory.allocations.host_bytes()
              << " uploaded=" << memory.experts->uploaded_bytes << std::endl;
    std::cout << "PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
