#include "ninfer/ops/gated_delta_product.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include <cuda_bf16.h>
#include <cmath>

namespace ninfer::ops {
namespace {
constexpr int H = 24, K = 128, V = 64, R = 3, warps = 4;
using B = __nv_bfloat16;

__device__ float sigmoid(float x) { return 1.F / (1.F + expf(-x)); }

// Each warp retains two value rows in registers across the entire sequence.
__global__ void recurrence(const B* q, const B* k, const B* v, const B* beta, const B* decay,
                           const B* a_log, const B* dt_bias, float* state, B* y, int tokens) {
    const int lane   = threadIdx.x % 32;
    const int row    = 2 * (blockIdx.x * warps + threadIdx.x / 32);
    const int head   = row / V;
    const float rate = expf(float(a_log[head]));
    float s[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[r][i] = state[(row + r) * K + lane + 32 * i];

    for (int t = 0; t < tokens; ++t) {
        const auto h       = std::size_t(t) * H + head;
        const float d      = float(decay[h]) + float(dt_bias[head]);
        const float retain = expf(-rate * (fmaxf(d, 0.F) + log1pf(expf(-fabsf(d)))));
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[r][i] *= retain;
#pragma unroll
        for (int j = 0; j <= R; ++j) {
            const auto idx = h * R + j;
            const B* x     = j == R ? q + h * K : k + idx * K;
            float vec[4], norm = 0.F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vec[i] = float(x[lane + 32 * i]);
                norm   = fmaf(vec[i], vec[i], norm);
            }
            const float inv      = rsqrtf(common::warp_sum(norm) + 1.e-6F);
            const float strength = j == R ? 0.F : sigmoid(float(beta[idx]));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float dot = 0.F;
#pragma unroll
                for (int i = 0; i < 4; ++i) dot = fmaf(s[r][i], vec[i], dot);
                dot           = common::warp_sum(dot) * inv;
                const int col = row % V + r;
                if (j == R) {
                    if (!lane) y[h * V + col] = __float2bfloat16_rn(dot * rsqrtf(float(K)));
                } else {
                    const float delta = strength * (float(v[idx * V + col]) - dot) * inv;
#pragma unroll
                    for (int i = 0; i < 4; ++i) s[r][i] = fmaf(delta, vec[i], s[r][i]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) state[(row + r) * K + lane + 32 * i] = s[r][i];
}

__global__ void gated_norm(B* y, const B* gate, const B* gain, float eps) {
    const auto offset = std::size_t(blockIdx.x) * H * V + (threadIdx.x / 32) * V + threadIdx.x % 32;
    float values[2], sum = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto idx = offset + 32 * i;
        const float g  = float(gate[idx]);
        values[i]      = float(y[idx]) * g * sigmoid(g);
        sum            = fmaf(values[i], values[i], sum);
    }
    const float inv = rsqrtf(common::warp_sum(sum) / V + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto idx = offset + 32 * i;
        y[idx]         = __float2bfloat16_rn(values[i] * inv * float(gain[idx % (H * V)]));
    }
}
} // namespace

void gated_delta_product(const DeltaProductInputs& p, Tensor& state, Tensor& output, float eps,
                         CudaExecutionView exec) {
    namespace op        = common::operand;
    constexpr auto name = "gated_delta_product";
    const int t         = p.q.ne[2];
    if (t <= 0 || !(eps > 0) || !std::isfinite(eps) || exec.device().type() != DeviceType::CUDA ||
        exec.multiprocessor_count() <= 0)
        throw std::invalid_argument("gated_delta_product: invalid tokens, epsilon or execution");
    op::tensor(state, DType::FP32, {K, V, H}, 4, name, "state", exec.device());
    op::tensor(output, DType::BF16, {V, H, t}, 2, name, "output", exec.device());
    const auto s = op::range(state, name), o = op::range(output, name);
    op::disjoint(s, o, name);
    auto input = [&](const Tensor& x, std::initializer_list<int> dims, const char* label) {
        op::tensor(x, DType::BF16, dims, 2, name, label, exec.device());
        op::disjoint(op::range(x, name), s, name);
        op::disjoint(op::range(x, name), o, name);
        return static_cast<const B*>(x.data);
    };
    const auto gate = input(p.gate, {V, H, t}, "gate"), gain = input(p.gain, {V, H}, "gain");
    auto* y      = static_cast<B*>(output.data);
    const auto q = input(p.q, {K, H, t}, "q"), k = input(p.k, {K, R, H, t}, "k"),
               v    = input(p.v, {V, R, H, t}, "v");
    const auto beta = input(p.beta, {R, H, t}, "beta"), decay = input(p.decay, {H, t}, "decay"),
               a = input(p.a_log, {H}, "A_log"), bias = input(p.dt_bias, {H}, "dt_bias");
    recurrence<<<H * V / (2 * warps), 32 * warps, 0, exec.stream()>>>(
        q, k, v, beta, decay, a, bias, static_cast<float*>(state.data), y, t);
    CUDA_CHECK(cudaGetLastError());
    gated_norm<<<t, H * 32, 0, exec.stream()>>>(y, gate, gain, eps);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
