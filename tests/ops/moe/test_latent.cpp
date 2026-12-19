#include "core/decode_graph.h"
#include "ninfer/ops/moe.h"
#include "ops/op_tester.h"

#include <array>
#include <numeric>

namespace ninfer::test {
namespace {
using namespace ops;
constexpr int H = 3072, L = 768, E = 512, K = 10;
constexpr LatentRouteProfile profile{{H, E, K}, L, 3.16F};
constexpr float epsilon = 1.e-5F;

int planning() {
    if (latent_sigmoid_route_workspace_capacity_bytes(profile, 1, 33) != 33 * E * sizeof(float) ||
        latent_rms_project_workspace_capacity_bytes(L, H, 1, 33) != 33 * L * 2)
        return 1;
    auto rejects = [](LatentRouteProfile p) {
        try {
            (void)latent_sigmoid_route_workspace_capacity_bytes(p, 1, 1);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    return !(rejects({{H, E, K - 1}, L, 1}) && rejects({{H, E / 2, K}, L, 1}) &&
             rejects({profile.route, L / 2, 1}) && rejects({profile.route, L, 0}) &&
             rejects({profile.route, L, std::numeric_limits<float>::quiet_NaN()}));
}

Weight matrix(const DeviceBuffer& storage, int n, int k) {
    const auto g = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                   std::array<std::uint64_t, 2>{unsigned(n), unsigned(k)});
    WeightParent parent{g, storage.device(), static_cast<const std::byte*>(storage.data())};
    return native_weight({g.shape, {{&parent, 0, g.elements}}});
}

int run(int tokens) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx        = cuda_environment().context;
    const auto exec  = ctx.execution_view();
    const int active = tokens == 1 ? 1 : tokens - 1;
    std::vector<float> x(H * tokens), gate(E * H), bias(E), down(L * H), up(H * L), gain(L),
        z(L * tokens);
    // Each column exercises a different case. Bias promotes a low-probability
    // expert, but must never contribute to the normalization denominator.
    constexpr std::array cols{H - 1, 0, H / 2, 63};
    bias[E - 2] = 1.25F;
    for (int e = 0; e < E; ++e) {
        gate[e * H + cols[0]] = float((e * 7) % 32 - 16) * .25F;
        gate[e * H + cols[2]] = -120.F;
        gate[e * H + cols[3]] = float(e % 17 - 8) * .5F;
    }
    // A sub-BF16 increment must lift the highest ID above the tie at 3.75.
    constexpr int extra         = 129;
    gate[(E - 1) * H + cols[0]] = 3.75F;
    gate[(E - 1) * H + extra]   = 1.F / 256;
    for (int j = 0; j < L; ++j) {
        gain[j] = .5F + (j % 8) * .125F;
        for (int c : cols) down[j * H + c] = float((j + c) % 31 - 15) * .125F;
    }
    for (int h = 0; h < H; ++h) up[h * L + (h * 37) % L] = (h % 2 ? 1.F : -1.F);

    std::vector<int> expected_ids(tokens * K, -1);
    std::vector<double> weights(tokens * K), latent(tokens * L), output(tokens * H);
    for (int t = 0; t < tokens; ++t) {
        const int col    = cols[t % cols.size()];
        x[t * H + col]   = 1.F;
        x[t * H + extra] = col == cols[0] ? 1.F : 0.F;
        if (t < active) {
            std::array<int, E> order;
            std::iota(order.begin(), order.end(), 0);
            std::array<double, E> prob;
            for (int e : order) {
                const double logit =
                    double(gate[e * H + col]) + gate[e * H + extra] * x[t * H + extra];
                prob[e] = 1. / (1. + std::exp(-logit));
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return prob[a] + bias[a] > prob[b] + bias[b]; });
            double sum = 0;
            for (int r = 0; r < K; ++r) sum += prob[order[r]];
            for (int r = 0; r < K; ++r) {
                expected_ids[t * K + r] = order[r];
                weights[t * K + r]      = profile.scale * prob[order[r]] / sum;
            }
        }
        double squares = 0;
        for (int j = 0; j < L; ++j) {
            latent[t * L + j] = down[j * H + col];
            const double v = z[t * L + j] = float((j + t) % 23 - 11) * (t % 3 == 1   ? 0.F
                                                                        : t % 3 == 2 ? .0001F
                                                                                     : .2F);
            squares += v * v;
        }
        for (int h = 0; h < H; ++h) {
            const int j = (h * 37) % L;
            output[t * H + h] =
                up[h * L + j] * z[t * L + j] * double(gain[j]) / std::sqrt(squares / L + epsilon);
        }
    }
    auto dx = to_device_bf16(x), dg = to_device_bf16(gate), db = to_device(bias),
         dd = to_device_bf16(down), du = to_device_bf16(up), dn = to_device_bf16(gain),
         dz = to_device(z), dv = to_device(std::vector<int>{active});
    const auto control = matrix(dg, E, H), wdown = matrix(dd, L, H), wup = matrix(du, H, L);
    GuardedDeviceBuffer ids(tokens * K * 4), coeff(tokens * K * 4), mid(tokens * L * 2),
        out(tokens * H * 2);
    ExpertRoutes routes{Tensor(ids.span(), DType::I32, {K, tokens}),
                        Tensor(coeff.span(), DType::FP32, {K, tokens})};
    Tensor projected(mid.span(), DType::BF16, {L, tokens}), y(out.span(), DType::BF16, {H, tokens});
    GuardedDeviceBuffer scratch(
        std::max(latent_sigmoid_route_workspace_capacity_bytes(profile, 1, tokens),
                 latent_rms_project_workspace_capacity_bytes(L, H, 1, tokens)));
    MemoryArena ws(scratch.span());
    auto launch = [&] {
        latent_sigmoid_route(Tensor(dx.span(), DType::BF16, {H, tokens}), profile, control,
                             Tensor(db.span(), DType::FP32, {E}), wdown, routes, projected,
                             {Tensor(dv.span(), DType::I32, {1}), tokens}, ws, exec);
        latent_rms_project(Tensor(dz.span(), DType::FP32, {L, tokens}),
                           Tensor(dn.span(), DType::BF16, {L}), epsilon, wup, y, ws, exec);
    };
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    if (tokens == 1) {
        graph.capture(ctx.stream(), launch);
        executable.instantiate(graph);
        executable.launch(ctx.stream());
    } else
        launch();
    ctx.synchronize();
    if (ws.used() != 0) throw std::runtime_error("workspace cursor leaked");
    if (from_device<int>(ids.data(), expected_ids.size()) != expected_ids)
        throw std::runtime_error("incorrect top-k ordering or mask");
    const auto values = from_device<float>(coeff.data(), weights.size());
    const std::vector<double> got(values.begin(), values.end());
    return verify_reduction("route weights", got, weights, {1e-6, 1e-7, 1e-6}) +
           verify_reduction("down", from_device_bf16(mid.data(), latent.size()), latent,
                            {0, 0, 0}) +
           verify_reduction("RMS and up", from_device_bf16(out.data(), output.size()), output,
                            {.004, 1e-6, .004}) +
           ids.verify_guards("ids") + coeff.verify_guards("weights") + mid.verify_guards("latent") +
           out.verify_guards("output") + scratch.verify_guards("workspace");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("latent/planning", planning);
    suite.add("latent/decode-graph", [] { return run(1); }, {{"execution", "graph"}});
    suite.add("latent/small", [] { return run(9); });
    suite.add("latent/prefill", [] { return run(33); });
    return suite.main(argc, argv);
}
