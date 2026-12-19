#include "models/mistral5/text.h"
#include "models/mistral5/experts.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/wide_residual.h"
#include <algorithm>
#include <array>

namespace ninfer::models::mistral5 {
namespace {
struct Profiles {
    ops::LatentRouteProfile route;
    ops::RoutedRelu2Profile routed;
    ops::ClampedRelu2Profile shared, dense;

    explicit Profiles(const Config& cfg)
        : route{{3072, 512, 10}, 768, cfg.route_scale}, routed{768, 4096, 512, 10, cfg.clamp},
          shared{3072, 4096, cfg.clamp}, dense{3072, 12288, cfg.clamp} {}
};

struct Buffers {
    Tensor streams, input, value;

    template <class Arena>
    Buffers(Arena& a, int t)
        : streams(a.alloc(DType::BF16, {3072, 3, t})), input(a.alloc(DType::BF16, {3072, t})),
          value(a.alloc(DType::BF16, {3072, t})) {}
};

struct Routed {
    Tensor shortcut, latent, sum, projected;
    ops::ExpertRoutes routes;

    template <class Arena>
    Routed(Arena& a, int t)
        : shortcut(a.alloc(DType::BF16, {3072, t})), latent(a.alloc(DType::BF16, {768, t})),
          sum(a.alloc(DType::FP32, {768, t})), projected(a.alloc(DType::BF16, {3072, t})),
          routes{a.alloc(DType::I32, {10, t}), a.alloc(DType::FP32, {10, t})} {}
};

const ExpertWeights* expert(const BlockWeights& w) {
    return w.ffn && w.ffn->experts ? &*w.ffn->experts : nullptr;
}
} // namespace

std::size_t text_workspace_bytes(const Config& cfg, int t, int context) {
    if (t < 1 || t > context || context > cfg.max_context || cfg.blocks.empty())
        throw std::invalid_argument("Mistral 5: invalid text extent");
    const Profiles p(cfg);
    WorkspaceLayoutBuilder a;
    (void)Buffers(a, t);
    std::size_t scratch = 0;
    bool experts        = false;
    for (const auto& block : cfg.blocks) {
        scratch = std::max(scratch, attention_workspace_bytes(block.mixer, t, context));
        if (block.ffn == FeedForward::Dense)
            scratch = std::max(scratch, ops::clamped_relu2_workspace_capacity_bytes(p.dense, 1, t));
        experts |= block.ffn == FeedForward::Experts;
    }
    if (experts) {
        (void)Routed(a, t);
        scratch =
            std::max({scratch, ops::latent_sigmoid_route_workspace_capacity_bytes(p.route, 1, t),
                      ops::clamped_relu2_workspace_capacity_bytes(p.shared, 1, t),
                      ops::routed_relu2_workspace_capacity_bytes(p.routed, 1, t),
                      ops::latent_rms_project_workspace_capacity_bytes(768, 3072, 1, t)});
    }
    (void)a.alloc_bytes(scratch);
    return a.peak_bytes();
}

void text_hidden(const Config& cfg, const TextWeights& w, ExpertSchedule& schedule,
                 const StateLayout& layout, MemorySpan state, int prefix, const Tensor& ids,
                 Tensor& hidden, MemoryArena& workspace, CudaExecutionView exec) {
    const int t = ids.ne[0];
    if (prefix < 0 || t < 1 || prefix > layout.capacity - t || layout.capacity > cfg.max_context ||
        w.blocks.empty() || w.blocks.size() != cfg.blocks.size() ||
        layout.blocks.size() != w.blocks.size())
        throw std::invalid_argument("Mistral 5: invalid block count or context");
    const Profiles p(cfg);
    auto scope = workspace.scope();
    Buffers b(workspace, t);
    std::optional<Routed> r;
    if (std::any_of(w.blocks.begin(), w.blocks.end(),
                    [](const auto& block) { return expert(block) != nullptr; }))
        r.emplace(workspace, t);

    // Every writer also computes the next normalized read(s). Routed experts
    // see the pre-mixer streams, the shared FFN sees the updated streams.
    std::array<ops::WideResidualRead, 2> reads;
    auto next = [&](std::size_t i) {
        std::size_t count = 1;
        if (i == w.blocks.size())
            reads[0] = {w.readout, w.norm, hidden};
        else {
            const auto& block = w.blocks[i];
            reads[0]          = {block.connection.read, block.connection.gain, b.input};
            if (const auto* e = expert(block))
                reads[count++] = {e->shortcut_read, e->shortcut_gain, r->shortcut};
        }
        return std::span<const ops::WideResidualRead>(reads.data(), count);
    };
    auto write = [&](const Connection& c, Tensor extra,
                     std::span<const ops::WideResidualRead> outputs) {
        ops::wide_residual_update(b.streams, {c.write, c.retention, b.value, extra, cfg.max_forget},
                                  outputs, cfg.epsilon, exec);
    };

    ops::embedding(ids, w.embedding, b.value, exec);
    ops::wide_residual_init(b.value, b.streams, next(0), cfg.epsilon, exec);
    for (std::size_t i = 0; i < w.blocks.size(); ++i) {
        const auto& block = w.blocks[i];
        const auto* e     = expert(block);
        if (e) {
            ops::latent_sigmoid_route(r->shortcut, p.route, e->gate, e->bias, e->down, r->routes,
                                      r->latent, {}, workspace, exec);
            schedule.start(e->bank, r->routes, exec);
        }
        auto cache = layout.bind(i, state);
        attention(cfg, block.attention, cache, prefix, b.input, b.value, workspace, exec);
        if (!block.ffn) {
            write(block.connection, {}, next(i + 1));
            continue;
        }
        const auto& f = *block.ffn;
        reads[0]      = {f.connection.read, f.connection.gain, b.input};
        write(block.connection, {}, std::span(reads).first(1));
        ops::clamped_relu2(b.input, e ? p.shared : p.dense, f.w1, f.w2, b.value, workspace, exec);
        Tensor extra;
        if (e) {
            schedule.finish(e->bank, p.routed, r->routes, r->latent, r->sum, workspace, exec);
            extra = r->projected;
            ops::latent_rms_project(r->sum, e->norm, cfg.epsilon, e->up, extra, workspace, exec);
        }
        write(f.connection, extra, next(i + 1));
    }
}
} // namespace ninfer::models::mistral5
