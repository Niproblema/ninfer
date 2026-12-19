#include "models/mistral5/program.h"
#include "core/transfer.h"
#include "ninfer/ops/linear_scores.h"
#include "ninfer/ops/target_logprobs.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace ninfer::models::mistral5 {

RankProgram::RankProgram(const Parameters& p, DeviceContext& device, bool gpu_timing)
    : shard_(p.shard), plan_(*p.layout), device_(device),
      experts_(shard_.sources, plan_.experts, device),
      frame_(device.device(), plan_.memory.persistent_device_bytes),
      state_(device.device(), plan_.state.bytes),
      storage_(device.device(), plan_.memory.workspace_device_bytes),
      staging_(plan_.memory.io_pinned_bytes), workspace_(storage_.span()), ready_(device),
      timer_(device, gpu_timing) {}

RankProgram::~RankProgram() {
    try {
        drain();
    } catch (...) {}
}

void RankProgram::validate_work(const ScoreWork& w, runtime::FrameKind kind) const {
    if (kind != runtime::FrameKind::Compute || phase_ != Phase::Idle || w.tokens.size() < 2 ||
        w.tokens.size() > std::size_t(plan_.chunk + 1) || w.prefix < 0 ||
        (w.prefix && w.prefix != committed_) || w.prefix > plan_.state.capacity - w.columns() ||
        w.first_column < 0 || w.first_column > w.columns())
        throw std::invalid_argument("Mistral 5: invalid score window");
    for (auto id : w.tokens)
        if (id < 0 || id >= 262144)
            throw std::invalid_argument("Mistral 5: token outside vocabulary");
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    const auto& w   = request.work;
    const auto exec = device_.execution_view();
    const int n     = w.columns();
    ticket_         = request.ticket;
    phase_          = Phase::Running;
    end_            = w.prefix + n;
    target_count_   = n - w.first_column;
    upload_start_   = experts_.uploaded_bytes();
    workspace_.reset_peak();
    timer_.begin();
    if (!w.prefix && plan_.state.recurrent_bytes)
        CUDA_CHECK(cudaMemsetAsync(state_.data(), 0, plan_.state.recurrent_bytes, exec.stream()));
    const auto bytes = w.tokens.size_bytes();
    const auto host  = plan_.host_ids.bind(staging_.span()).subspan(0, bytes);
    std::memcpy(host.data, w.tokens.data(), bytes);
    copy_bytes_async(plan_.ids.region.bind(frame_.span()).subspan(0, bytes), host, exec);
    const auto tokens = plan_.ids.bind(frame_.span());
    auto hidden       = plan_.hidden.bind(frame_.span()).slice(1, 0, n);
    text_hidden(shard_.config, shard_.weights, experts_, plan_.state, state_.span(), w.prefix,
                tokens.slice(0, 0, n), hidden, workspace_, exec);
    const auto logprobs = plan_.logprobs.bind(frame_.span());
    for (int col = w.first_column; col < n; col += plan_.head_columns) {
        const int count = std::min(n - col, plan_.head_columns);
        auto scope      = workspace_.scope();
        auto logits     = workspace_.alloc(DType::FP32, {262144, count});
        ops::linear_scores(hidden.slice(1, col, count), shard_.weights.output, logits, exec);
        auto output = logprobs.slice(0, col - w.first_column, count);
        ops::target_logprobs(logits, tokens.slice(0, col + 1, count), 262144, output, exec);
    }
    if (target_count_) {
        const auto length = target_count_ * sizeof(float);
        copy_bytes_async(plan_.host_logprobs.bind(staging_.span()).subspan(0, length),
                         plan_.logprobs.region.bind(frame_.span()).subspan(0, length), exec);
    }
    timer_.record_result();
    ready_.record(exec.stream());
    peak_ = std::max(peak_, workspace_.peak_used());
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() {
    if (phase_ == Phase::Idle || phase_ == Phase::Result || !ready_.ready()) return {};
    if (phase_ == Phase::Running) {
        const auto* data =
            static_cast<const float*>(plan_.host_logprobs.bind(staging_.span()).data);
        std::vector<float> result(data, data + target_count_);
        for (float p : result)
            if (!std::isfinite(p))
                throw std::runtime_error("Mistral 5: nonfinite target log probability");
        phase_ = Phase::Result;
        return runtime::ResultReady<ExecutionTypes>{ticket_, std::move(result), {}};
    }
    RankExecutionObservation observed;
    observed.workspace_peak_bytes   = workspace_.peak_used();
    observed.measurement_peak_bytes = peak_;
    observed.expert_upload_bytes    = experts_.uploaded_bytes() - upload_start_;
    timer_.observe_result(observed.gpu);
    phase_ = Phase::Idle;
    return runtime::DeviceRetired{ticket_, command_, observed, {}};
}

void RankProgram::prepare_commit(runtime::ExecutionTicket ticket, ExecutionTypes::Commit&) const {
    if (ticket != ticket_ || phase_ != Phase::Result)
        throw std::logic_error("Mistral 5: stale score commit");
}

void RankProgram::commit(runtime::ExecutionTicket, runtime::CommandSequence command,
                         ExecutionTypes::Commit) {
    committed_ = end_;
    command_   = command;
    phase_     = Phase::Retiring;
}

void RankProgram::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    if (ticket != ticket_ || phase_ == Phase::Idle)
        throw std::logic_error("Mistral 5: stale discard");
    committed_ = 0;
    command_   = command;
    phase_     = Phase::Retiring;
}

void RankProgram::validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const {
    throw std::logic_error("causal scoring does not request decisions");
}

void RankProgram::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence,
                         runtime::DecisionInput&& input) {
    validate_decision(ticket, input);
}

void RankProgram::drain() {
    device_.synchronize();
    phase_     = Phase::Idle;
    committed_ = 0;
}

void RankProgram::reset_measurement_peaks() noexcept {
    peak_ = 0;
    workspace_.reset_peak();
}

RankMemoryUsage RankProgram::observe_resources() const {
    RankMemoryUsage out;
    out.allocations           = plan_.memory;
    out.workspace             = {workspace_.used(), plan_.memory.workspace_device_bytes, peak_};
    auto& moe                 = out.experts.emplace();
    moe.host_weights_bytes    = out.allocations.host_weights_bytes;
    moe.registered_host_bytes = out.allocations.registered_weights_bytes;
    const auto& cfg           = plan_.experts.cache.config;
    moe.cache_bytes           = cfg.capacity_bytes;
    moe.fixed_bytes           = cfg.fixed_bytes;
    moe.window_bytes          = cfg.capacity_bytes - cfg.fixed_bytes;
    moe.window_count          = moe.window_bytes != 0;
    moe.uploaded_bytes        = experts_.uploaded_bytes();
    return out;
}
} // namespace ninfer::models::mistral5
