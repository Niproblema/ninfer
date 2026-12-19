#include "fixture.h"
#include "models/mistral5/experts.h"
#include "models/mistral5/text.h"
#include "core/decode_graph.h"

namespace ninfer::test {
namespace {
using namespace models::mistral5;
using nano::H;
constexpr float eps = 1.e-5F;

// Only the last ten experts have nonzero weights. Their rows select channel
// zero with E2M1 code 2 and a unit K32 scale. The bias selects those ten.
struct Bank {
    WeightGeometry g;
    PinnedHostBuffer host;
    DeviceBuffer gpu;
    WeightParent parent;

    Bank(int n, int k, bool resident)
        : g(weight_geometry(QType::MXFP4, QuantLayout::RowGroupScale,
                            std::array<std::uint64_t, 3>{512, unsigned(n), unsigned(k)})),
          host(resident ? 0 : g.bytes),
          gpu(cuda_environment().context.device(), resident ? g.bytes : 0) {
        auto span = resident ? gpu.span() : host.span();
        parent    = {g, span.device, static_cast<const std::byte*>(span.data)};
        std::vector<unsigned char> data(10 * n * k / 2);
        for (int i = 0; i < 10 * n; ++i) data[i * k / 2] = 2;
        if (resident) {
            gpu.fill();
            gpu.copy_from_host(data.data(), data.size(), g.code_bytes - data.size());
            CUDA_CHECK(cudaMemset(static_cast<std::byte*>(gpu.data()) + g.scale_offset, 127,
                                  g.scale_bytes));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        } else {
            auto* p = static_cast<unsigned char*>(span.data);
            std::memset(p, 0, g.code_bytes);
            std::memcpy(p + g.code_bytes - data.size(), data.data(), data.size());
            std::memset(p + g.scale_offset, 127, g.scale_bytes);
        }
    }

    WeightBankView view() const {
        return bind_weight_bank(parent, describe_weight_bank(g, {0, 512, g.shape[1], g.shape[1]}));
    }
};

double bf(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

// The two halves of each embedding are +1 and -1. Sparse V reads +1.
// With unit write/retain the mixer leaves (2,0), so only the pre-mixer
// shortcut has a nonzero second half. All three streams remain equal.
std::vector<double> reference(int t, FeedForward ffn) {
    double a = 2, b = 0;
    if (ffn != FeedForward::None) {
        const double x      = bf(3 / std::sqrt(4.5 + eps));
        const double shared = bf(std::pow(16 * std::tanh(x / 16), 2));
        double routed       = 0;
        if (ffn == FeedForward::Experts) {
            const double latent = bf(1.5 / std::sqrt(2.25 + eps));
            const double z      = 3.16 * std::pow(16 * std::tanh(latent / 16), 2);
            routed              = bf(z / std::sqrt(z * z + eps));
        }
        a = bf(a + shared + routed);
        b = bf(b + shared + routed);
    }
    a                = bf(1.5 * a);
    b                = bf(1.5 * b);
    const double rms = std::sqrt((a * a + b * b) / 2 + eps);
    std::vector<double> out(t * H);
    for (int i = 0; i < t * H; ++i) out[i] = (i % H < H / 2 ? a : b) / rms;
    return out;
}

int planning() {
    const auto matrix = [](unsigned n, unsigned k) {
        const auto g = weight_geometry(QType::MXFP4, QuantLayout::RowGroupScale,
                                       std::array<std::uint64_t, 3>{512, n, k});
        return describe_weight_bank(g, {0, 512, n, n});
    };
    const ExpertBankCacheSpec host{matrix(4096, 768), matrix(768, 4096), false};
    std::array banks{host, host, host};
    banks[1].resident = true;
    const std::array fixed{ExpertKey{{0}, 1}, ExpertKey{{0}, 2}, ExpertKey{{2}, 1}};
    const auto plan  = plan_experts(banks, 64, fixed);
    const auto entry = plan.cache.banks.front().entry_bytes;
    if (plan.cache.config.fixed_bytes != 3 * entry ||
        plan.cache.config.capacity_bytes != (3 + 511) * entry)
        throw std::runtime_error("Mistral 5: incorrect shared miss window");
    for (const auto key : {ExpertKey{{1}, 0}, ExpertKey{{0}, 512}, ExpertKey{{3}, 0}, fixed[0]}) {
        try {
            (void)plan_experts(banks, 1, std::array{fixed[0], key});
        } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("Mistral 5: invalid fixed key accepted");
    }
    return 0;
}

int run(FeedForward kind, bool resident = true, unsigned keep = 0) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    const Config cfg{{{0, Mixer::Sparse, kind}}, 4, eps, 1.e-6F, 0.F, 16.F, 3.16F};
    nano::Fixture f;
    const auto gain = f.constant(H, 1), zero = f.constant(3, 0);
    const Connection c{gain, zero, zero, zero};
    auto embedding = f.matrix(2, H, false, -1);
    std::vector<float> row(H, 1);
    std::fill(row.begin() + H / 2, row.end(), -1);
    auto words = bf16_words(row);
    f.buffers.back().copy_from_host(words.data(), H * 2, H * 2);
    TextWeights weights{embedding, {{c, f.sparse(), {}}}, zero, gain, {}};
    std::optional<Bank> first, second;
    std::vector<ExpertBankSource> sources;
    std::vector<ExpertBankCacheSpec> specs;
    if (kind != FeedForward::None) {
        const int width = kind == FeedForward::Dense ? 12288 : 4096;
        auto& ff        = weights.blocks[0].ffn.emplace(
            FeedForwardWeights{c, f.matrix(width, H, true, 0), f.matrix(H, width, true, 0), {}});
        if (kind == FeedForward::Experts) {
            first.emplace(4096, 768, resident);
            second.emplace(768, 4096, resident);
            ExpertBankSource source{first->view(), second->view()};
            if (!resident) {
                source.gate_up_upload = first->host.cuda_view(ctx.device());
                source.down_upload    = second->host.cuda_view(ctx.device());
            }
            sources.push_back(source);
            specs.push_back({source.gate_up.layout, source.down.layout, resident});
            std::vector<float> bias(512);
            std::fill(bias.end() - 10, bias.end(), 1.F);
            auto& d = f.buffers.emplace_back(to_device(bias));
            const Tensor bias_tensor(d.span(), DType::FP32, {512});
            ff.experts = ExpertWeights{zero,
                                       f.constant(H, -1),
                                       f.matrix(512, H, false, -1),
                                       bias_tensor,
                                       f.matrix(768, H, false, H - 1),
                                       f.matrix(H, 768, false, 0),
                                       f.constant(768, 1),
                                       {0}};
        }
    }
    std::vector<ExpertKey> fixed;
    for (unsigned i = 0; i < keep; ++i) fixed.push_back({{0}, 511 - i});
    const auto plan = plan_experts(specs, 3, fixed);
    if (keep) {
        const auto entry = plan.cache.banks.front().entry_bytes;
        if (plan.cache.config.fixed_bytes != keep * entry ||
            plan.cache.config.capacity_bytes != (keep + std::min(30U, 512 - keep)) * entry)
            throw std::runtime_error("incorrect fixed expert budget");
    }
    ExpertSchedule schedule(sources, plan, ctx);
    auto layout = plan_state(cfg, 4);
    GuardedDeviceBuffer state(layout.bytes);
    int failures = 0;
    for (int prefix : {0, 3}) {
        const int t = prefix ? 1 : 3;
        auto data   = to_device(std::vector<int>(t, 1));
        Tensor ids(data.span(), DType::I32, {t});
        GuardedDeviceBuffer scratch(text_workspace_bytes(cfg, t, prefix + t)), out(H * t * 2);
        MemoryArena arena(scratch.span());
        Tensor hidden(out.span(), DType::BF16, {H, t});
        auto launch = [&] {
            text_hidden(cfg, weights, schedule, layout, state.span(), prefix, ids, hidden, arena,
                        exec);
        };
        DecodeGraphDefinition graph;
        DecodeGraphExecutable executable;
        if (resident && prefix) {
            graph.capture(ctx.stream(), launch);
            executable.instantiate(graph);
            executable.launch(ctx.stream());
        } else
            launch();
        ctx.synchronize();
        if (arena.used()) throw std::runtime_error("text workspace leaked");
        failures += verify_reduction("text hidden", from_device_bf16(out.data(), t * H),
                                     reference(t, kind), {.004, 1e-6, .005});
        failures += out.verify_guards("hidden") + scratch.verify_guards("workspace");
    }
    const auto expected =
        resident ? 0 : (20 - std::min(keep, 10U)) * plan.cache.banks.front().payload_bytes;
    if (schedule.uploaded_bytes() != expected)
        throw std::runtime_error("wrong distinct expert upload volume");
    return failures + state.verify_guards("state");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    using namespace ninfer::models::mistral5;
    OpSuite suite(false);
    suite.add("text/planning", planning);
    suite.add("text/mixer", [] { return run(FeedForward::None); });
    suite.add("text/dense", [] { return run(FeedForward::Dense); });
    suite.add("text/resident", [] { return run(FeedForward::Experts); });
    suite.add("text/streamed", [] { return run(FeedForward::Experts, false); });
    suite.add("text/fixed", [] { return run(FeedForward::Experts, false, 4); });
    suite.add("text/all_fixed", [] { return run(FeedForward::Experts, false, 512); });
    return suite.main(argc, argv);
}
