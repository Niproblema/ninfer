#include "core/decode_graph.h"
#include "ninfer/ops/sparse_mqa.h"
#include "ops/float_codec.h"
#include "ops/op_tester.h"
#include <numeric>

namespace ninfer::test {
namespace {
using namespace ops;
constexpr int top = 2048, D = 256, H = 16;
using Byte = std::uint8_t;

int planning() {
    if (sparse_index_workspace_capacity_bytes(1, top) != 0 ||
        sparse_index_workspace_capacity_bytes(1, top + 1) != (top + 1) * 4 ||
        sparse_index_workspace_capacity_bytes(128, top + 1) != (top + 1) * 4 ||
        sparse_index_workspace_capacity_bytes(128, 1 << 20) != 64 * 1024 * 1024)
        return 1;
    for (auto [t, c] : {std::pair{0, 1}, {2, 1}, {1, (1 << 20) + 1}}) {
        try {
            (void)sparse_index_workspace_capacity_bytes(t, c);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}

// Build packed bytes with the independent host codec and replace the input
// with represented values for the subsequent FP64 attention oracle.
std::vector<Byte> pack_ref(std::vector<float>& x, std::vector<float>* v = nullptr) {
    const int groups = v ? 4 : 1, width = v ? 256 : 128, stride = 132 * groups;
    const int n = x.size() / width;
    std::vector<Byte> bytes(n * stride);
    for (int r = 0; r < n; ++r)
        for (int g = 0; g < groups; ++g) {
            auto* src  = (g < 2 ? x.data() : v->data()) + r * width + (g % 2) * 128;
            float peak = 0.F;
            for (int i = 0; i < 128; ++i) peak = std::max(peak, std::abs(src[i]));
            const float scale =
                peak ? std::exp2(std::max(-126., std::ceil(std::log2(double(peak) / 448.)))) : 0.F;
            std::memcpy(bytes.data() + r * stride + groups * 128 + 4 * g, &scale, 4);
            for (int i = 0; i < 128; ++i) {
                const auto code =
                    float_codec::encode_e4m3fn_rne_satfinite(scale ? src[i] / scale : 0.F);
                bytes[r * stride + g * 128 + i] = code;
                src[i]                          = float_codec::decode_e4m3fn(code) * scale;
            }
        }
    return bytes;
}

int scale_edges() {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    std::vector<float> rows(4 * 128);
    rows[128]              = -0x1p-50F;
    rows[256]              = 0x1p-122F;
    rows[384]              = 448.F * 0x1p-60F;
    auto input             = to_device_bf16(rows);
    auto kv                = rows;
    const auto index_bytes = pack_ref(rows);
    auto values            = kv;
    const auto kv_bytes    = pack_ref(kv, &values);
    GuardedDeviceBuffer index(index_bytes.size()), cache(kv_bytes.size());
    Tensor ix(index.span(), DType::U8, {132, 4}), dst(cache.span(), DType::U8, {528, 2});
    const Tensor x(input.span(), DType::BF16, {D, 2});
    pack_sparse_index(x.view({128, 4}), ix, exec);
    pack_sparse_kv(x, x, dst, exec);
    ctx.synchronize();
    if (from_device<Byte>(index.data(), index_bytes.size()) != index_bytes ||
        from_device<Byte>(cache.data(), kv_bytes.size()) != kv_bytes)
        throw std::runtime_error("incorrect zero or tiny sparse FP8 group");
    return index.verify_guards("index") + cache.verify_guards("kv");
}

std::vector<int> select_ref(int t, int n, const std::vector<float>& iq,
                            const std::vector<float>& ik, const std::vector<float>& weights) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (n <= top) return order;
    std::vector<double> scores(n);
    for (int i : order)
        for (int h = t * 4; h < t * 4 + 4; ++h) {
            double dot = 0;
            for (int j = 0; j < 128; ++j) dot += double(iq[h * 128 + j]) * ik[i * 128 + j];
            scores[i] += weights[h] * std::max(dot, 0.);
        }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return scores[a] > scores[b]; });
    order.resize(top);
    std::sort(order.begin(), order.end());
    return order;
}

void attend_ref(const std::vector<int>& ids, const float* q, const float* k, const float* v,
                double* out) {
    std::vector<double> logits(ids.size());
    for (std::size_t j = 0; j < ids.size(); ++j) {
        for (int d = 0; d < D; ++d) logits[j] += double(q[d]) * k[ids[j] * D + d];
        logits[j] /= std::sqrt(D);
    }
    const double peak = *std::max_element(logits.begin(), logits.end());
    double sum        = 0;
    for (std::size_t j = 0; j < ids.size(); ++j) {
        const double weight = std::exp(logits[j] - peak);
        sum += weight;
        for (int d = 0; d < D; ++d) out[d] += weight * v[ids[j] * D + d];
    }
    for (int d = 0; d < D; ++d) out[d] /= sum;
}

int run(int tokens, int context) {
    if (cuda_unavailable()) throw OpTestSkip("no usable CUDA device");
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    std::vector<float> q(tokens * H * D), k(context * D), v(context * D), iq(tokens * 4 * 128),
        ik(context * 128), weights(tokens * 4);
    fill_uniform(q, 1, -2.F, 2.F);
    fill_uniform(k, 2, -1.F, 1.F);
    fill_uniform(v, 3, -2.F, 2.F);
    fill_uniform(ik, 4, -1.F, 1.F);
    for (auto* a : {&q, &k, &v, &ik}) round_to_bf16(*a);
    std::fill_n(k.begin(), 128, 0.F);
    v[0]   = 448.F / 128;
    v[128] = 452.F / 128;
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < 4; ++h) {
            // Exact binary scores, including all-tied rows and negative weights.
            weights[4 * t + h]                         = t % 3 == 1 ? 0.F : (h - 2) * .5F;
            iq[(4 * t + h) * 128 + (h * 37 + t) % 128] = h % 2 ? 1.F : -1.F;
        }
    auto dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v),
         diq = to_device_bf16(iq), dik = to_device_bf16(ik), dw = to_device_bf16(weights);
    const auto pq = pack_ref(iq), pk = pack_ref(ik), kv = pack_ref(k, &v);
    GuardedDeviceBuffer a(pq.size()), b(pk.size()), c(kv.size()), di(tokens * top * 4),
        out(q.size() * 2), scratch(sparse_index_workspace_capacity_bytes(tokens, context));
    MemoryArena ws(scratch.span());
    Tensor qa(a.span(), DType::U8, {132, 4 * tokens}), ka(b.span(), DType::U8, {132, context}),
        cache(c.span(), DType::U8, {528, context}), ids(di.span(), DType::I32, {top, tokens}),
        y(out.span(), DType::BF16, {D, H, tokens});
    auto launch = [&] {
        pack_sparse_index(Tensor(diq.span(), DType::BF16, {128, 4 * tokens}), qa, exec);
        pack_sparse_index(Tensor(dik.span(), DType::BF16, {128, context}), ka, exec);
        pack_sparse_kv(Tensor(dk.span(), DType::BF16, {D, context}),
                       Tensor(dv.span(), DType::BF16, {D, context}), cache, exec);
        sparse_index(qa, ka, Tensor(dw.span(), DType::BF16, {4, tokens}), ids, ws, exec);
        sparse_mqa(Tensor(dq.span(), DType::BF16, {D, H, tokens}), cache, ids, y, exec);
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
    if (from_device<Byte>(a.data(), pq.size()) != pq ||
        from_device<Byte>(b.data(), pk.size()) != pk ||
        from_device<Byte>(c.data(), kv.size()) != kv)
        throw std::runtime_error("incorrect FP8 cache bytes");
    auto got = from_device<int>(di.data(), tokens * top);
    std::vector<double> ref(q.size());
    for (int t = 0; t < tokens; ++t) {
        const auto expected = select_ref(t, context - tokens + t + 1, iq, ik, weights);
        auto first          = got.begin() + t * top;
        std::sort(first, first + expected.size());
        if (!std::equal(expected.begin(), expected.end(), first) ||
            !std::all_of(first + expected.size(), first + top, [](int id) { return id == -1; }))
            throw std::runtime_error("incorrect causal selection at token " + std::to_string(t));
        for (int h = 0; h < H; ++h) {
            const int offset = (t * H + h) * D;
            attend_ref(expected, q.data() + offset, k.data(), v.data(), ref.data() + offset);
        }
    }
    return verify_reduction("sparse MQA", from_device_bf16(out.data(), ref.size()), ref,
                            {.004, 1e-6, .005}) +
           a.verify_guards("index q") + b.verify_guards("index k") + c.verify_guards("kv") +
           di.verify_guards("ids") + out.verify_guards("out") + scratch.verify_guards("workspace");
}
} // namespace
} // namespace ninfer::test

int main(int argc, char** argv) {
    using namespace ninfer::test;
    OpSuite suite(false);
    suite.add("sparse/planning", planning);
    suite.add("sparse/scale_edges", scale_edges);
    suite.add("sparse/short", [] { return run(5, 5); });
    suite.add("sparse/decode", [] { return run(1, 4099); }, {{"execution", "graph"}});
    suite.add("sparse/boundary", [] { return run(19, 2065); });
    return suite.main(argc, argv);
}
