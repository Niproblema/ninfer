#include "core/decode_graph.h"
#include "ninfer/ops/moe.h"
#include "ops/op_tester.h"

#include <array>

namespace ninfer::test {
namespace {
using namespace ops;
constexpr int H = 3072;

int planning() {
    for (int width : {4096, 12288}) {
        if (clamped_relu2_workspace_capacity_bytes({H, width, 16.F}, 1, 65) !=
            std::size_t(width) * 65 * 2)
            return 1;
    }
    for (auto p :
         std::array<ClampedRelu2Profile, 5>{{{H, 4096, 0.F},
                                             {H, 4096, -1.F},
                                             {H, 4096, std::numeric_limits<float>::infinity()},
                                             {H, 2048, 16.F},
                                             {H / 2, 4096, 16.F}}}) {
        try {
            (void)clamped_relu2_workspace_capacity_bytes(p, 1, 1);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}

// Sparse rows span the full contraction, including adjacent K32 groups.
// Keep the scalar reference independent of both the device codec and matrix layout.
struct Matrix {
    static constexpr std::array codes{0x38, 0xc0, 0x32, 0xba, 0x01, 0x7e, 0x28, 0xb0};
    static constexpr std::array values{1., -2., .625, -1.25, 1. / 512., 448., .25, -.5};
    int k;
    WeightGeometry g;
    DeviceBuffer storage;
    Weight w;

    int column(int row, int i) const {
        const std::array positions{0, 31, 32, 127, 128, k / 2, k - 64, k - 1};
        return (positions[i] + row * 53) % k;
    }

    int exponent(int row, int col) const { return (row + col / 32) % 4 - 2; }

    Matrix(int n, int width)
        : k(width), g(weight_geometry(QType::MXFP8, QuantLayout::RowGroupScale,
                                      std::array<std::uint64_t, 2>{unsigned(n), unsigned(k)})),
          storage(cuda_environment().context.device(), g.bytes) {
        std::vector<unsigned char> data(g.bytes);
        for (int r = 0; r < n; ++r) {
            for (int j = 0; j < k; j += 32)
                data[g.scale_offset + (r * k + j) / 32] = 127 + exponent(r, j);
            for (int i = 0; i < int(codes.size()); ++i)
                data[r * k + column(r, i)] = codes[(i + r) % codes.size()];
        }
        storage.copy_from_host(data.data(), g.bytes);
        WeightParent parent{g, storage.device(), static_cast<const std::byte*>(storage.data())};
        w = native_weight({g.shape, {{&parent, 0, g.elements}}});
    }

    double dot(int row, const float* x) const {
        double sum = 0;
        for (int i = 0; i < int(values.size()); ++i) {
            const int c = column(row, i);
            sum += x[c] * std::ldexp(values[(i + row) % values.size()], exponent(row, c));
        }
        return sum;
    }
};

float bf16(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

int run(int width, int tokens) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    const ClampedRelu2Profile profile{H, width, 16.F};
    Matrix first(width, H), second(H, width);
    std::vector<float> input(tokens * H), mid(width);
    std::vector<double> expected(tokens * H);
    for (int t = 0; t < tokens; ++t) {
        auto* x = input.data() + t * H;
        // Exact BF16 inputs exercise negative, unsaturated, saturated and zero rows.
        for (int h = 0; h < H; ++h)
            x[h] = ((h * 17 + t * 7) % 29 - 14) * (t % 4 == 3   ? 0.F
                                                   : t % 4 == 2 ? .25F
                                                                : 1.F / 512);
        for (int j = 0; j < width; ++j) {
            const double a = profile.clamp_scale *
                             std::tanh(double(bf16(first.dot(j, x))) / profile.clamp_scale);
            mid[j]         = a > 0 ? bf16(a * a) : 0.F;
        }
        for (int h = 0; h < H; ++h) expected[t * H + h] = bf16(second.dot(h, mid.data()));
    }
    auto dx = to_device_bf16(input);
    Tensor x(dx.span(), DType::BF16, {H, tokens});
    GuardedDeviceBuffer out(tokens * H * 2),
        scratch(clamped_relu2_workspace_capacity_bytes(profile, 1, tokens));
    Tensor y(out.span(), DType::BF16, {H, tokens});
    MemoryArena ws(scratch.span());
    auto launch = [&] { clamped_relu2(x, profile, first.w, second.w, y, ws, exec); };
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
    const auto got = from_device_bf16(out.data(), expected.size());
    int failures   = verify_reduction("clamped_relu2", got, expected, {.0005, 1e-6, .008});
    if (tokens == 1) {
        dx.fill();
        executable.launch(ctx.stream());
        ctx.synchronize();
        const auto replay = from_device_bf16(out.data(), expected.size());
        if (!std::all_of(replay.begin(), replay.end(), [](double x) { return x == 0; })) ++failures;
    }
    return failures + out.verify_guards("output") + scratch.verify_guards("scratch");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("relu2/planning", planning);
    suite.add("relu2/shared-decode", [] { return run(4096, 1); }, {{"execution", "graph"}});
    suite.add("relu2/dense-decode", [] { return run(12288, 1); }, {{"execution", "graph"}});
    suite.add("relu2/dense-small", [] { return run(12288, 9); });
    suite.add("relu2/shared-prefill", [] { return run(4096, 65); });
    suite.add("relu2/dense-prefill", [] { return run(12288, 64); });
    return suite.main(argc, argv);
}
