#include "core/decode_graph.h"
#include "core/expert_cache.h"
#include "ninfer/ops/moe.h"
#include "ops/op_tester.h"

#include <array>
#include <chrono>

namespace ninfer::test {
namespace {
using namespace ops;
constexpr int H = 768, I = 4096, K = 10;
constexpr RoutedRelu2Profile profile{H, I, K, K, 16.F};

WeightGeometry geometry(int n, int k, int count) {
    return weight_geometry(QType::MXFP4, QuantLayout::RowGroupScale,
                           std::array<std::uint64_t, 3>{unsigned(count), unsigned(n), unsigned(k)});
}

WeightBankLayout layout(const WeightGeometry& g) {
    return describe_weight_bank(g, {0, unsigned(g.shape[0]), g.shape[1], g.shape[1]});
}

int planning() {
    const auto up = layout(geometry(I, H, 512)), down = layout(geometry(H, I, 512));
    const auto req = describe_expert_cache(std::array{ExpertBankCacheSpec{up, down}}, {});
    const auto& b  = req.banks.at(0);
    if (b.entry_bytes != 3342336 || b.payload_bytes != b.entry_bytes ||
        up.codes.expert_stride != I * H / 2 || down.scales.expert_stride != I * H / 32 ||
        req.entry_count != 512 || req.divisor_bytes != 0)
        return 1;
    auto p         = profile;
    p.experts      = 512;
    const auto one = routed_relu2_workspace_capacity_bytes(p, 1, 1);
    if (!one || routed_relu2_workspace_capacity_bytes(p, 1, 8) < one) return 1;
    p.clamp_scale = 0;
    try {
        (void)routed_relu2_workspace_capacity_bytes(p, 1, 1);
        return 1;
    } catch (const std::invalid_argument&) { return 0; }
}

struct Bank {
    WeightGeometry g;
    PinnedHostBuffer bytes;
    WeightParent host;
    DeviceBuffer resident;
    WeightParent gpu;

    Bank(int n, int k, unsigned seed)
        : g(geometry(n, k, K)), bytes(g.bytes),
          host{g, Device::cpu(), static_cast<const std::byte*>(bytes.data())},
          resident(cuda_environment().context.device(), g.bytes),
          gpu{g, resident.device(), static_cast<const std::byte*>(resident.data())} {
        auto* raw = static_cast<unsigned char*>(bytes.data());
        std::mt19937 rng(seed);
        for (std::size_t i = 0; i < g.code_bytes; ++i) raw[i] = rng() & 255;
        for (std::size_t i = 0; i < g.scale_bytes; ++i) raw[g.scale_offset + i] = 118 + rng() % 5;
        resident.copy_from_host(raw, g.bytes);
    }

    WeightBankView view(bool cached) const {
        return bind_weight_bank(cached ? host : gpu, layout(g));
    }

    // Independent scalar E2M1 decode and FP64 reduction over the original host rows.
    template <class T>
    double dot(int expert, int row, const T* x) const {
        constexpr std::array levels{0., .5, 1., 1.5, 2., 3., 4., 6.};
        const auto n = g.shape[1], k = g.shape[2];
        const auto* raw    = static_cast<const unsigned char*>(bytes.data());
        const auto offset  = (expert * n + row) * k;
        const auto* codes  = raw + offset / 2;
        const auto* scales = raw + K * n * k / 2 + offset / 32;
        double sum         = 0;
        for (unsigned j = 0; j < k; j += 32) {
            double group = 0;
            for (unsigned i = j; i < j + 32; ++i) {
                const int code = (codes[i / 2] >> (4 * (i % 2))) & 15;
                group += x[i] * levels[code & 7] * (code & 8 ? -1 : 1);
            }
            sum += std::ldexp(group, int(scales[j / 32]) - 127);
        }
        return sum;
    }
};

int run(bool cached) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx         = cuda_environment().context;
    const auto exec   = ctx.execution_view();
    const auto device = ctx.device();
    Bank up(I, H, 101), down(H, I, 203);
    const int tokens = cached ? 3 : 1;
    std::vector<float> input(tokens * H), coeff(tokens * K);
    fill_uniform(input, 17, -4.F, 4.F);
    round_to_bf16(input);
    std::vector<int> ids(tokens * K);
    std::vector<double> expected(tokens * H), activation(I);
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < K; ++r) {
            const int index = t * K + r;
            const int e = ids[index] = t == 2 || (t == 1 && r == 1) ? -1 : (r * 7 + t) % K;
            coeff[index]             = e < 0 ? 0.F : (r + 1) * .03125F;
            if (e < 0 || (cached && e == 4)) continue;
            for (int i = 0; i < I; ++i) {
                const auto x  = up.dot(e, i, input.data() + t * H);
                const auto a  = std::max(0., 16. * std::tanh(x / 16.));
                activation[i] = a * a;
            }
            for (int h = 0; h < H; ++h)
                expected[t * H + h] += coeff[index] * down.dot(e, h, activation.data());
        }
    }

    ExpertBankSource source{up.view(cached), down.view(cached)};
    if (cached) {
        source.gate_up_upload = up.bytes.cuda_view(device);
        source.down_upload    = down.bytes.cuda_view(device);
    }
    const std::array sources{source};
    const auto entry    = describe_expert_cache(sources, {}).banks.front().entry_bytes;
    const auto capacity = cached ? (K - 1) * entry : 0;
    const auto req      = describe_expert_cache(sources, {.capacity_bytes = capacity});
    ExpertCache cache(sources, req, ctx, ctx.transfer_view());
    std::vector<ExpertKey> keys;
    std::vector<ExpertPlacement> placements;
    if (cached) {
        for (int e = K - 1; e >= 0; --e) {
            if (e == 4) continue;
            keys.push_back({{0}, unsigned(e)});
            placements.push_back({keys.back(), placements.size() * entry});
        }
        cache.replace({0, capacity, 256}, placements);
        cache.prepare({keys});
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (!cache.progress().required_published) {
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("MXFP4 expert upload timed out");
        }
    }
    auto dx = to_device_bf16(input), di = to_device(ids), dc = to_device(coeff);
    Tensor x(dx.span(), DType::BF16, {H, tokens});
    ExpertRoutes routes{Tensor(di.span(), DType::I32, {K, tokens}),
                        Tensor(dc.span(), DType::FP32, {K, tokens})};
    GuardedDeviceBuffer out(tokens * H * sizeof(float));
    Tensor y(out.span(), DType::FP32, {H, tokens});
    GuardedDeviceBuffer scratch(routed_relu2_workspace_capacity_bytes(profile, 1, tokens));
    MemoryArena arena(scratch.span());
    const auto use = cache.acquire(keys, exec);
    if (!use) throw std::runtime_error("published experts unavailable");
    auto launch = [&] { routed_relu2(x, profile, cache.view({0}), routes, y, arena, exec); };
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    if (cached) {
        graph.capture(ctx.stream(), launch);
        executable.instantiate(graph);
        executable.launch(ctx.stream());
    } else {
        launch();
    }
    ctx.synchronize();
    if (arena.used() != 0) throw std::runtime_error("workspace cursor leaked");
    const auto values = from_device<float>(out.data(), expected.size());
    const std::vector<double> got(values.begin(), values.end());
    if (cached && !std::all_of(got.begin() + 2 * H, got.end(), [](double v) { return v == 0; }))
        throw std::runtime_error("inactive token produced nonzero output");
    int failures = verify_reduction("routed_relu2", got, expected, {2e-5, 1e-5, 5e-5});
    if (cached) {
        // Replay with no routes. Old scratch and destination values must not survive.
        di.fill(0xff);
        dc.fill();
        executable.launch(ctx.stream());
        ctx.synchronize();
        const auto replay = from_device<float>(out.data(), expected.size());
        if (!std::all_of(replay.begin(), replay.end(), [](float v) { return v == 0; })) ++failures;
    }
    cache.release(*use, exec);
    ctx.synchronize();
    return failures + out.verify_guards("output") + scratch.verify_guards("workspace");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("mxfp4/planning", planning);
    suite.add("mxfp4/resident-decode", [] { return run(false); });
    suite.add("mxfp4/indexed-graph", [] { return run(true); }, {{"execution", "graph"}});
    return suite.main(argc, argv);
}
