#include "core/decode_graph.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ops/op_tester.h"

namespace ninfer::test {
namespace {
constexpr int H = 24, K = 128, V = 64, R = 3;
constexpr float eps = 1.e-5F;

double sigmoid(double x) { return 1. / (1. + std::exp(-x)); }

double bf(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

std::vector<float> sample(int n, int seed) {
    std::vector<float> x(n);
    fill_uniform(x, seed, -1.F, 1.F);
    round_to_bf16(x);
    return x;
}

struct Inputs {
    int t;
    std::vector<float> q = sample(t * H * K, 1), k = sample(t * H * R * K, 2),
                       v = sample(t * H * R * V, 3), beta = sample(t * H * R, 4),
                       decay = sample(t * H, 5), a = sample(H, 6), bias = sample(H, 7),
                       gate = sample(t * H * V, 8), gain = sample(H * V, 9);

    explicit Inputs(int tokens) : t(tokens) {
        std::fill_n(q.begin(), K, 0.F);
        std::fill_n(k.begin() + K, R * K, 0.F);
        decay[1] = 100.F;
        decay[2] = -100.F;
        beta[2]  = 12.F;
        beta[5]  = -12.F;
    }
};

std::array<double, K> normalize(const float* x) {
    double ss = 1.e-6;
    for (int i = 0; i < K; ++i) ss += double(x[i]) * x[i];
    std::array<double, K> out;
    for (int i = 0; i < K; ++i) out[i] = x[i] / std::sqrt(ss);
    return out;
}

// Scalar FP64 reference, explicitly applying the three rank-one corrections.
std::vector<double> reference(const Inputs& p, std::vector<double>& state) {
    std::vector<double> y(p.t * H * V);
    for (int h = 0; h < H; ++h) {
        auto* s = state.data() + h * V * K;
        for (int t = 0; t < p.t; ++t) {
            const int a         = t * H + h;
            const double d      = double(p.decay[a]) + p.bias[h];
            const double retain = std::exp(-std::exp(double(p.a[h])) * std::log1p(std::exp(d)));
            for (int i = 0; i < V * K; ++i) s[i] *= retain;
            for (int j = 0; j < R; ++j) {
                const int b  = a * R + j;
                const auto k = normalize(p.k.data() + b * K);
                for (int r = 0; r < V; ++r) {
                    auto* row    = s + r * K;
                    double error = p.v[b * V + r];
                    for (int i = 0; i < K; ++i) error -= row[i] * k[i];
                    const double step = sigmoid(p.beta[b]) * error;
                    for (int i = 0; i < K; ++i) row[i] += step * k[i];
                }
            }
            const auto q   = normalize(p.q.data() + a * K);
            double squares = 0;
            for (int r = 0; r < V; ++r) {
                double value = 0;
                for (int i = 0; i < K; ++i) value += s[r * K + i] * q[i];
                const int idx  = a * V + r;
                const double g = p.gate[idx];
                y[idx]         = bf(value / std::sqrt(K)) * g * sigmoid(g);
                squares += y[idx] * y[idx];
            }
            for (int r = 0; r < V; ++r)
                y[a * V + r] *= p.gain[h * V + r] / std::sqrt(squares / V + eps);
        }
    }
    return y;
}

int run(int t) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    Inputs p(t);
    const auto initial = sample(H * V * K, 20);
    std::vector<double> expected(initial.begin(), initial.end());
    std::vector<DeviceBuffer> storage;
    auto input = [&](const std::vector<float>& values, std::initializer_list<int> dims) {
        auto& buf = storage.emplace_back(to_device_bf16(values));
        return Tensor(buf.span(), DType::BF16, dims);
    };
    ops::DeltaProductInputs inputs{
        input(p.q, {K, H, t}),    input(p.k, {K, R, H, t}), input(p.v, {V, R, H, t}),
        input(p.beta, {R, H, t}), input(p.decay, {H, t}),   input(p.a, {H}),
        input(p.bias, {H}),       input(p.gate, {V, H, t}), input(p.gain, {V, H})};
    GuardedDeviceBuffer ds(initial.size() * 4), dy(t * H * V * 2);
    ds.copy_from_host(initial.data(), initial.size() * 4);
    Tensor state(ds.span(), DType::FP32, {K, V, H}), y(dy.span(), DType::BF16, {V, H, t});
    auto launch = [&] { ops::gated_delta_product(inputs, state, y, eps, exec); };
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    if (t == 1) {
        graph.capture(ctx.stream(), launch);
        executable.instantiate(graph);
    }
    int failures = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (t == 1)
            executable.launch(ctx.stream());
        else
            launch();
        const auto ref = reference(p, expected);
        ctx.synchronize();
        const auto f = from_device<float>(ds.data(), expected.size());
        const std::vector<double> got(f.begin(), f.end());
        failures += verify_reduction("delta state", got, expected, {3.e-6, 2.e-6, 1.e-5});
        failures += verify_reduction("gated output", from_device_bf16(dy.data(), ref.size()), ref,
                                     {.004, 1.e-5, .012});
    }
    return failures + ds.verify_guards("state") + dy.verify_guards("output");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("delta/decode", [] { return run(1); }, {{"execution", "graph"}});
    suite.add("delta/prefill", [] { return run(7); });
    return suite.main(argc, argv);
}
