#include "core/decode_graph.h"
#include "ninfer/ops/wide_residual.h"
#include "ops/op_tester.h"

#include <array>

namespace ninfer::test {
namespace {
using namespace ops;
constexpr int H = 3072, T = 3, M = H * T;
constexpr float eps = 1.e-5F;

double rounded(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

double sigmoid(double x) { return 1. / (1. + std::exp(-x)); }

int run() {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    std::vector<float> embedding(M), v(M), extra(M), gain(H), gain2(H);
    for (int i = 0; i < 2 * H; ++i) {
        embedding[i] = (i % 13 - 6) * .125F;
        v[i]         = (i % 17 - 8) * .25F;
        extra[i]     = (i % 23 - 11) * .03125F;
    }
    for (int i = 0; i < H; ++i) {
        gain[i]  = .75F + (i % 5) * .125F;
        gain2[i] = 1.F - (i % 8) * .0625F;
    }
    const std::vector<float> a{-1.F, 0.F, 2.F}, b{1.F, -2.F, -.5F};
    auto dx = to_device_bf16(embedding), dv = to_device_bf16(v), de = to_device_bf16(extra),
         dg = to_device_bf16(gain), dg2 = to_device_bf16(gain2), da = to_device_bf16(a),
         db = to_device_bf16(b);
    GuardedDeviceBuffer state(3 * M * 2), out(M * 2), other(M * 2);
    Tensor streams(state.span(), DType::BF16, {H, 3, T}), x(dx.span(), DType::BF16, {H, T});
    Tensor la(da.span(), DType::BF16, {3}), lb(db.span(), DType::BF16, {3});
    std::array reads{WideResidualRead{la, Tensor(dg.span(), DType::BF16, {H}),
                                      Tensor(out.span(), DType::BF16, {H, T})},
                     WideResidualRead{lb, Tensor(dg2.span(), DType::BF16, {H}),
                                      Tensor(other.span(), DType::BF16, {H, T})}};
    WideResidualUpdate update{la, lb, Tensor(dv.span(), DType::BF16, {H, T}), {}, .1F};
    auto aliases      = reads;
    aliases[1].output = aliases[0].output;
    try {
        wide_residual_init(x, streams, aliases, eps, exec);
        return 1;
    } catch (const std::invalid_argument&) {}
    std::vector<double> expected(3 * M);
    int failures = 0;
    for (int step = 0; step < 3; ++step) {
        const int count     = step == 1 ? 1 : 2;
        const auto selected = std::span(reads).first(count);
        if (step == 0) wide_residual_init(x, streams, selected, eps, exec);
        if (step == 1) wide_residual_update(streams, update, selected, eps, exec);
        if (step == 2) {
            update.extra = Tensor(de.span(), DType::BF16, {H, T});
            DecodeGraphDefinition graph;
            DecodeGraphExecutable executable;
            graph.capture(ctx.stream(),
                          [&] { wide_residual_update(streams, update, selected, eps, exec); });
            executable.instantiate(graph);
            executable.launch(ctx.stream());
            ctx.synchronize();
        }
        ctx.synchronize();
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < 3; ++s)
                for (int h = 0; h < H; ++h) {
                    const int i        = t * H + h;
                    auto& dst          = expected[(3 * t + s) * H + h];
                    const double delta = v[i] + (step == 2 ? extra[i] : 0.);
                    dst = step ? rounded(dst * (1. - update.max_forget * sigmoid(-b[s])) +
                                         2. * sigmoid(a[s]) * delta)
                               : embedding[i];
                }
        failures += verify_reduction("streams", from_device_bf16(state.data(), expected.size()),
                                     expected, {.0005, 1e-6, .008});
        for (int r = 0; r < count; ++r) {
            const auto& logits = r ? b : a;
            const auto& weight = r ? gain2 : gain;
            std::vector<double> ref(M);
            for (int t = 0; t < T; ++t) {
                double ss = 0;
                for (int h = 0; h < H; ++h) {
                    double mix = 0;
                    for (int s = 0; s < 3; ++s)
                        mix += rounded(sigmoid(logits[s])) * expected[(t * 3 + s) * H + h];
                    const double y = ref[t * H + h] = rounded(mix);
                    ss += y * y;
                }
                for (int h = 0; h < H; ++h)
                    ref[t * H + h] = rounded(ref[t * H + h] * weight[h] / std::sqrt(ss / H + eps));
            }
            failures += verify_reduction("read", from_device_bf16(reads[r].output.data, M), ref,
                                         {.001, 1e-6, .01});
        }
    }
    return failures + state.verify_guards("state") + out.verify_guards("out") +
           other.verify_guards("other");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("wide/update-and-read", run);
    return suite.main(argc, argv);
}
