#include "models/mistral5/attention.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include <array>

namespace ninfer::test {
namespace {
using namespace models::mistral5;
constexpr int H = 3072;
constexpr std::array<float, 4> signal{.25F, .5F, -.25F, -.5F};
constexpr float eps = 1.e-5F;

// All projections pick a single channel, giving a tractable analytic reference
// through the full native projections, convolution, recurrent update and readout.
struct Fixture {
    std::vector<DeviceBuffer> buffers;

    Weight matrix(int n, int k, bool mx, int source, int stride = 1) {
        const auto g = weight_geometry(mx ? QType::MXFP8 : QType::BF16,
                                       mx ? QuantLayout::RowGroupScale : QuantLayout::Contiguous,
                                       std::array<std::uint64_t, 2>{unsigned(n), unsigned(k)});
        std::vector<unsigned char> data(g.bytes);
        if (mx) std::fill(data.begin() + g.scale_offset, data.end(), 127);
        if (source >= 0)
            for (int r = 0; r < n; r += stride) {
                const int index = r * k + source;
                if (mx)
                    data[index] = 0x38;
                else {
                    const auto one = f32_to_bf16(1.F);
                    std::memcpy(data.data() + 2 * index, &one, 2);
                }
            }
        auto& buf = buffers.emplace_back(to_device(data));
        WeightParent parent{g, buf.device(), static_cast<const std::byte*>(buf.data())};
        return native_weight({g.shape, {{&parent, 0, g.elements}}});
    }

    Tensor constant(int n, float value) {
        auto& buf = buffers.emplace_back(to_device_bf16(std::vector<float>(n, value)));
        return Tensor(buf.span(), DType::BF16, {n});
    }

    Tensor taps(int n) {
        std::vector<float> data(4 * n);
        std::fill_n(data.begin() + 2 * n, n, .5F);
        std::fill_n(data.begin() + 3 * n, n, 1.F);
        auto& buf = buffers.emplace_back(to_device_bf16(data));
        return Tensor(buf.span(), DType::BF16, {n, 4});
    }

    AttentionWeights delta() {
        return DeltaWeights<Weight, Tensor>{matrix(3072, H, false, 0),
                                            matrix(9216, H, false, 0),
                                            matrix(4608, H, false, 1),
                                            matrix(72, H, false, -1),
                                            matrix(24, H, false, -1),
                                            matrix(1536, H, false, 0),
                                            matrix(H, 1536, false, 1535),
                                            taps(3072),
                                            taps(9216),
                                            taps(4608),
                                            constant(24, 0),
                                            constant(24, 0),
                                            constant(1536, 1)};
    }

    AttentionWeights sparse() {
        return SparseWeights<Weight, Tensor>{matrix(4096, H, true, 0),
                                             matrix(256, H, true, 1),
                                             matrix(256, H, true, 1),
                                             matrix(H, 4096, true, 4095),
                                             matrix(512, H, true, 0, 128),
                                             matrix(128, H, false, 2, 128),
                                             matrix(4, H, false, 0),
                                             constant(H, 1),
                                             constant(H, 0),
                                             constant(128, 1),
                                             constant(128, 0)};
    }
};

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
    Fixture f;
    const auto weights = kind == Mixer::Sparse ? f.sparse() : f.delta();
    double scalar      = 0;
    int failures       = 0;
    for (int prefix : {0, prefill}) {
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
    suite.add("attention/delta", [] { return run(Mixer::DeltaProduct); });
    suite.add("attention/sparse", [] { return run(Mixer::Sparse); });
    suite.add("attention/boundary", [] { return run(Mixer::Sparse, true); });
    return suite.main(argc, argv);
}
