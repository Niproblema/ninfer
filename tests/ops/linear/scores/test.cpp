#include "ninfer/ops/linear_scores.h"

#include "core/decode_graph.h"
#include "cuda_fixture.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/suite.h"

#include <cmath>
#include <numeric>

using namespace ninfer;
using namespace ninfer::test;

namespace {
constexpr int N = 262144, K = 3072;

// FP32 accumulation of exact BF16 products. A BF16 output boundary misses the normwise
// bound by two orders of magnitude.
constexpr ReductionCriterion kFp32Criterion{
    /*relative_l2=*/1.0 / 65536.0,
    /*gross_absolute=*/1.0 / 4096.0,
    /*gross_relative_to_max_reference=*/1.0 / 16384.0,
};

// Odd columns keep every partial sum exact in FP32, so any narrower intermediate shows.
// Even columns use full BF16 significands and exercise FP32 rounding.
std::vector<float> activation(int tokens) {
    std::vector<float> values(std::size_t(K) * tokens);
    for (int c = 0; c < tokens; ++c)
        for (int k = 0; k < K; ++k) {
            const float value = float((k * 31 + c * 17 + (k * c) % 101) % 257 - 128) / 64.0F;
            values[std::size_t(c) * K + k] =
                c % 2 ? value : bf16_to_f32(f32_to_bf16(value * 1.3719F));
        }
    return values;
}

// Short calls check every row. Longer calls check both edges and a stride coprime to every
// tile, while the sentinel scan still covers the complete output.
std::vector<int> checked_rows(int tokens) {
    std::vector<int> rows;
    if (tokens <= 8) {
        rows.resize(N);
        std::iota(rows.begin(), rows.end(), 0);
        return rows;
    }
    for (int row = 0; row < N; ++row)
        if (row < 512 || row >= N - 512 || row % 61 == 0) rows.push_back(row);
    return rows;
}

int run(const direct_bf16_weight::DeviceWeight& weight, int tokens, bool graph) {
    const auto label  = "linear_scores T=" + std::to_string(tokens);
    const auto values = activation(tokens);
    const auto words  = bf16_words(values);
    GuardedDeviceBuffer input(words.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer output(std::size_t(N) * tokens * sizeof(float));
    input.copy_from_host(words.data(), input.bytes());
    output.fill(0xff);
    Tensor x(input.span(), DType::BF16, {K, tokens});
    Tensor scores(output.span(), DType::FP32, {N, tokens});
    auto& device = cuda_environment().context;
    if (graph) {
        DecodeGraphDefinition definition;
        definition.capture(device.stream(), [&] {
            ops::linear_scores(x, weight.view(), scores, device.execution_view());
        });
        DecodeGraphExecutable executable;
        executable.instantiate(definition);
        executable.launch(device.stream());
        device.synchronize();
    } else {
        ops::linear_scores(x, weight.view(), scores, cuda_environment().default_execution);
        cuda_synchronize();
    }

    const auto actual = from_device<float>(output.data(), std::size_t(N) * tokens);
    int failures      = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (!std::isfinite(actual[i])) {
            std::cerr << label << ": unwritten or non-finite score at " << i << '\n';
            ++failures;
            break;
        }
    const auto rows = checked_rows(tokens);
    std::vector<double> got(rows.size() * tokens), expected(got.size());
    parallel_rows(
        int(rows.size()), std::uint64_t(rows.size()) * tokens * K, [&](int first, int last) {
            for (int i = first; i < last; ++i)
                for (int c = 0; c < tokens; ++c) {
                    const auto at = std::size_t(i) * tokens + c;
                    got[at]       = actual[std::size_t(c) * N + rows[i]];
                    expected[at]  = direct_bf16_weight::dot_fp64(
                        weight.host, rows[i], std::span(values).subspan(std::size_t(c) * K, K));
                }
        });
    failures += verify_reduction(label, got, expected, kFp32Criterion);
    failures += verify_exact((label + " preserves input").c_str(),
                             from_device<std::uint16_t>(input.data(), words.size()), words);
    failures += weight.verify_preserved(label);
    failures += input.verify_guards(label + " input guards");
    failures += output.verify_guards(label + " output guards");
    return failures;
}

template <class Function>
int expect_invalid(const char* label, Function&& function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << label << ": expected invalid_argument\n";
    return 1;
}

int validation(const direct_bf16_weight::DeviceWeight& weight) {
    const auto execution = cuda_environment().default_execution;
    GuardedDeviceBuffer input(std::size_t(K) * 2 * sizeof(std::uint16_t));
    GuardedDeviceBuffer output(std::size_t(N) * 2 * sizeof(float));
    Tensor x(input.span(), DType::BF16, {K, 2});
    Tensor scores(output.span(), DType::FP32, {N, 2});
    int failures = 0;
    failures += expect_invalid("linear_scores rejects BF16 scores", [&] {
        Tensor wrong(output.span(), DType::BF16, {N, 2});
        ops::linear_scores(x, weight.view(), wrong, execution);
    });
    failures += expect_invalid("linear_scores rejects a column mismatch", [&] {
        Tensor wrong(output.span(), DType::FP32, {N, 1});
        ops::linear_scores(x, weight.view(), wrong, execution);
    });
    failures += expect_invalid("linear_scores rejects an unregistered shape", [&] {
        auto wrong = weight.view();
        wrong.n = wrong.shape[0] = wrong.padded_shape[0] = N / 2;
        Tensor half(output.span(), DType::FP32, {N / 2, 2});
        ops::linear_scores(x, wrong, half, execution);
    });
    failures += expect_invalid("linear_scores rejects scores over the weight", [&] {
        Tensor alias({const_cast<void*>(weight.view().qdata), std::size_t(N) * 2 * sizeof(float),
                      weight.device.device()},
                     DType::FP32, {N, 2});
        ops::linear_scores(x, weight.view(), alias, execution);
    });
    return failures;
}
} // namespace

int main(int argc, char** argv) {
    OpSuite suite;
    constexpr std::array kTokens{1, 2, 8, 9, 16, 17, 32, 33, 64, 65, 130};
    std::vector<OpCase> cases;
    for (int tokens : kTokens)
        cases.push_back({"linear_scores/n262144_k3072/t" + std::to_string(tokens),
                         {{"format", "bf16"}, {"execution", "eager"}}});
    cases.push_back(
        {"linear_scores/n262144_k3072/t1/graph", {{"format", "bf16"}, {"execution", "graph"}}});
    cases.push_back({"linear_scores/validation", {{"format", "bf16"}, {"execution", "eager"}}});
    suite.add(std::move(cases), [=](std::span<const std::size_t> selected) {
        const direct_bf16_weight::DeviceWeight weight(
            direct_bf16_weight::make_patterned(N, K, 0x5c07e5U));
        int failures = 0;
        for (const auto index : selected) {
            if (index < kTokens.size())
                failures += run(weight, kTokens[index], false);
            else if (index == kTokens.size())
                failures += run(weight, 1, true);
            else
                failures += validation(weight);
        }
        return failures;
    });
    return suite.main(argc, argv);
}
