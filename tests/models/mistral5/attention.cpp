#include "fixture.h"
#include "core/decode_graph.h"
#include <array>

namespace ninfer::test {
namespace {
using namespace models::mistral5;
constexpr int H = 3072;
constexpr std::array<float, 4> signal{.25F, .5F, -.25F, -.5F};
constexpr float eps = 1.e-5F;

double bf(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

double silu(double x) { return x / (1 + std::exp(-x)); }

double reference(Mixer kind, int token, double& state) {
    if (kind == Mixer::Sparse) {
        // q is all ones, keys and values are exactly representable in FP8.
        double numerator = 0, denominator = 0;
        for (int i = 0; i <= token; ++i) {
            const double a = std::exp(16. * signal[i]);
            numerator += signal[i] * a;
            denominator += a;
        }
        return numerator / denominator;
    }
    const double x = bf(silu(token ? 1.5 : 1.));
    const double k = x / std::sqrt(128 * x * x + 1e-6);
    const double v = bf(silu(signal[token] + (token ? .5 * signal[token - 1] : 0)));
    state *= .5;
    for (int i = 0; i < 3; ++i) state += .5 * (v - 128 * k * state) * k;
    const double gated = bf(128 * state * k / std::sqrt(128.)) * silu(1);
    return gated / std::sqrt(gated * gated + eps);
}

// Position zero has the highest attention logit but the only negative index
// key in the active channel. At position 2048 the indexer must evict it,
// retaining the new token and 2047 zero values. Uniform scores would instead
// evict the new token. Both errors are visible in the projected output.
double boundary_reference(int token) {
    const double v  = token == 2048 ? .5 : .75;
    const int zeros = token == 2048 ? 2047 : token;
    return v / (1. + zeros * std::exp(-16. * v));
}

int snapshot() {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    const Config config{{{0, Mixer::Sparse, FeedForward::None},
                         {1, Mixer::DeltaProduct, FeedForward::None},
                         {2, Mixer::Sparse, FeedForward::None}},
                        32,
                        eps,
                        1.e-6F,
                        .1F,
                        16.F,
                        3.16F};
    constexpr int committed = 3;
    const auto original = plan_state(config, 7), resumed = plan_state(config, 19);
    const auto n = original.snapshot_bytes(committed);
    if (n != original.recurrent_bytes + 2 * 660 * committed ||
        n != resumed.snapshot_bytes(committed))
        throw std::runtime_error("incorrect compact snapshot size");
    GuardedDeviceBuffer input(original.bytes), image(n), output(resumed.bytes);
    std::vector<std::uint8_t> source(original.bytes), expected(resumed.bytes, 0xa5),
        actual(resumed.bytes);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::uint8_t((i * 17 + i / 256) % 251);
    std::copy_n(source.begin(), original.recurrent_bytes, expected.begin());
    for (const int i : {0, 2}) {
        const auto a = std::get<SparseState<TensorRegion>>(original.blocks[i]);
        const auto b = std::get<SparseState<TensorRegion>>(resumed.blocks[i]);
        std::copy_n(source.begin() + a.index.region.offset, 132 * committed,
                    expected.begin() + b.index.region.offset);
        std::copy_n(source.begin() + a.kv.region.offset, 528 * committed,
                    expected.begin() + b.kv.region.offset);
    }
    input.copy_from_host(source.data(), source.size());
    output.fill(0xa5);
    original.save(committed, input.span(), image.span(), exec);
    resumed.restore(committed, image.span(), output.span(), exec);
    ctx.synchronize();
    output.copy_to_host(actual.data(), actual.size());
    if (actual != expected) throw std::runtime_error("incorrect restored bytes or modified suffix");
    return input.verify_guards("source") + image.verify_guards("snapshot") +
           output.verify_guards("resumed");
}

int run(Mixer kind, bool boundary = false) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx         = cuda_environment().context;
    const auto exec   = ctx.execution_view();
    const int prefill = boundary ? 2048 : 3;
    const Config config{{{0, kind, FeedForward::None}}, prefill + 1, eps, 1.e-6F, .1F, 16.F, 3.16F};
    const auto layout = plan_state(config, prefill + 1);
    GuardedDeviceBuffer backing(layout.bytes);
    backing.fill();
    auto state = layout.bind(0, backing.span());
    nano::Fixture f;
    const auto weights = kind == Mixer::Sparse ? f.sparse() : f.delta();
    double scalar      = 0;
    int failures       = 0;
    for (int prefix : {0, prefill}) {
        if (prefix) {
            // Destroy the live state between prefill and graph replay. The
            // subsequent scalar checks require both history and recurrent data.
            const auto bytes = layout.snapshot_bytes(prefix);
            PinnedHostBuffer image(bytes);
            try {
                layout.save(prefix, backing.span(), image.span().subspan(0, bytes - 1), exec);
                throw std::runtime_error("short snapshot accepted");
            } catch (const std::invalid_argument&) {}
            try {
                layout.restore(prefix, backing.span().subspan(0, bytes), backing.span(), exec);
                throw std::runtime_error("overlapping snapshot accepted");
            } catch (const std::invalid_argument&) {}
            layout.save(prefix, backing.span(), image.span(), exec);
            ctx.synchronize();
            backing.fill(0xff);
            layout.restore(prefix, image.span(), backing.span(), exec);
            ctx.synchronize();
        }
        const int t = prefix ? 1 : prefill;
        std::vector<float> x(H * t);
        std::vector<double> expected(H * t);
        for (int i = 0; i < t; ++i) {
            const int token = prefix + i;
            x[H * i]        = 1.F;
            if (boundary) {
                x[H * i + 1] = token == 0 ? .75F : token == 2048 ? .5F : 0.F;
                x[H * i + 2] = token == 0 ? -1.F : 1.F;
            } else {
                x[H * i + 1] = signal[token];
            }
            const double value =
                boundary ? boundary_reference(token) : reference(kind, token, scalar);
            std::fill_n(expected.begin() + H * i, H, value);
        }
        auto dx = to_device_bf16(x);
        GuardedDeviceBuffer out(t * H * 2), scratch(attention_workspace_bytes(kind, t, prefix + t));
        Tensor input(dx.span(), DType::BF16, {H, t}), y(out.span(), DType::BF16, {H, t});
        MemoryArena arena(scratch.span());
        auto launch = [&] { attention(config, weights, state, prefix, input, y, arena, exec); };
        DecodeGraphDefinition graph;
        DecodeGraphExecutable executable;
        if (prefix) {
            graph.capture(ctx.stream(), launch);
            executable.instantiate(graph);
            executable.launch(ctx.stream());
        } else
            launch();
        ctx.synchronize();
        if (arena.used()) throw std::runtime_error("attention scratch leaked");
        failures +=
            verify_reduction("projected attention", from_device_bf16(out.data(), expected.size()),
                             expected, {.004, 1e-6, .005});
        if (const auto* d = std::get_if<DeltaState<Tensor>>(&state)) {
            const auto history = from_device_bf16(d->v.data, 3 * 4608);
            for (int j = 0; j < 3; ++j)
                for (int c = 0; c < 4608; ++c)
                    if (history[j * 4608 + c] != signal[prefix + t - 3 + j])
                        throw std::runtime_error("incorrect value convolution history");
            const auto actual = from_device<float>(d->recurrent.data, 128 * 64 * 24);
            failures += verify_reduction(
                "projected delta state", std::vector<double>(actual.begin(), actual.end()),
                std::vector<double>(actual.size(), scalar), {3.e-6, 2.e-6, 1.e-5});
        }
        failures += out.verify_guards("output") + scratch.verify_guards("workspace");
    }
    return failures + backing.verify_guards("state");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    using namespace ninfer::models::mistral5;
    OpSuite suite(false);
    suite.add("attention/snapshot", snapshot);
    suite.add("attention/delta", [] { return run(Mixer::DeltaProduct); });
    suite.add("attention/sparse", [] { return run(Mixer::Sparse); });
    suite.add("attention/boundary", [] { return run(Mixer::Sparse, true); });
    return suite.main(argc, argv);
}
