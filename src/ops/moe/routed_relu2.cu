#include "ops/moe/operands.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda/std/bit>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int hidden = 768, intermediate = 4096, routes = 10;
constexpr int warps = 4;

struct Matrix {
    const std::byte* codes;
    const std::byte* scales;
    const std::uint64_t* offsets;
    const std::uint32_t* indices;
    std::uint64_t code_stride, scale_stride;
    unsigned count;
};

Matrix matrix(const ExpertMatrixDeviceView& v) {
    return {v.codes,       v.scales,       v.offsets,       v.expert_indices,
            v.code_stride, v.scale_stride, v.physical_count};
}

struct Planes {
    const unsigned* codes;
    const unsigned char* scales;
};

__device__ Planes locate(Matrix m, unsigned id) {
    std::uint64_t codes, scales;
    if (m.offsets) {
        codes = scales = m.offsets[id];
        if (codes == kExpertAbsentOffset) return {};
    } else {
        const unsigned slot = m.indices ? m.indices[id] : id;
        if (slot >= m.count) return {};
        codes  = slot * m.code_stride;
        scales = slot * m.scale_stride;
    }
    return {reinterpret_cast<const unsigned*>(m.codes + codes),
            reinterpret_cast<const unsigned char*>(m.scales + scales)};
}

// Read complete 16-byte vectors from the aligned input or FP32 intermediate.
template <class Input>
struct ActivationBlock {
    Input values[8];
};

template <class Input>
__device__ ActivationBlock<Input> load_block(const Input* x) {
    const auto* words = reinterpret_cast<const uint4*>(x);
    if constexpr (sizeof(Input) == 2) {
        return cuda::std::bit_cast<ActivationBlock<Input>>(words[0]);
    } else {
        struct Pair {
            uint4 lo, hi;
        };

        return cuda::std::bit_cast<ActivationBlock<Input>>(Pair{words[0], words[1]});
    }
}

// One warp contracts a row. Each four lanes share one K32 exponent.
// Convert four packed pairs per lane using Blackwell E2M1 instructions.
template <int K, class Input>
__device__ float dot(Planes w, int row, const Input* x) {
    const int lane = threadIdx.x % 32;
    float sum      = 0;
#pragma unroll 1
    for (int i = lane; i < K / 8; i += 32) {
        const unsigned packed = w.codes[row * (K / 8) + i];
        const unsigned e      = w.scales[row * (K / 32) + i / 4];
        const float scale     = __uint_as_float(e ? e << 23 : 0x00400000u);
        const auto block      = load_block(x + i * 8);
        float group           = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 pair = __nv_cvt_fp4x2_to_halfraw2(packed >> (8 * j), __NV_E2M1);
            const float2 v     = __half22float2(pair);
            group              = fmaf(v.x, float(block.values[2 * j]), group);
            group              = fmaf(v.y, float(block.values[2 * j + 1]), group);
        }
        sum = fmaf(group, scale, sum);
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}

template <bool First>
__global__ void project(Matrix matrix, const int* ids, const __nv_bfloat16* x, float* activation,
                        float* partial, float cap, int experts) {
    constexpr int rows      = First ? intermediate : hidden;
    const int row           = blockIdx.x * warps + threadIdx.x / 32;
    const std::size_t route = blockIdx.y;
    const unsigned id       = ids[route];
    const auto w            = id < unsigned(experts) ? locate(matrix, id) : Planes{};
    float value             = 0;
    if (w.codes) {
        if constexpr (First) {
            value = dot<hidden>(w, row, x + route / routes * hidden);
        } else {
            value = dot<intermediate>(w, row, activation + route * intermediate);
        }
    }
    if (threadIdx.x % 32 == 0) {
        if constexpr (First) {
            const float a                  = cap * tanhf(value / cap);
            activation[route * rows + row] = a < 0 ? 0 : a * a;
        } else {
            partial[route * rows + row] = value;
        }
    }
}

__global__ void combine(const float* partial, const float* coefficients, float* y) {
    const int col           = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t start = blockIdx.y * routes;
    float sum               = 0;
#pragma unroll
    for (int i = 0; i < routes; ++i)
        sum = fmaf(partial[(start + i) * hidden + col], coefficients[start + i], sum);
    y[blockIdx.y * hidden + col] = sum;
}

constexpr int chunk = 65535 / routes;
} // namespace

std::size_t routed_relu2_workspace_capacity_bytes(const RoutedRelu2Profile& p, int first,
                                                  int last) {
    detail::validate_interval(first, last);
    if (p.hidden != hidden || p.intermediate != intermediate || p.top_k != routes ||
        p.experts < routes || !std::isfinite(p.clamp_scale) || p.clamp_scale <= 0)
        throw std::invalid_argument("routed_relu2: unsupported geometry or clamp");
    return std::size_t(std::min(last, chunk)) * routes * (hidden + intermediate) * sizeof(float);
}

void routed_relu2(const Tensor& x, const RoutedRelu2Profile& p, const ExpertBankDeviceView& bank,
                  const ExpertRoutes& r, Tensor& y, MemoryArena& ws, CudaExecutionView exec) {
    const int tokens = x.ne[1];
    const auto bytes = routed_relu2_workspace_capacity_bytes(p, tokens, tokens);
    detail::MoeOperands operands("routed_relu2", exec);
    operands.input(x, hidden);
    operands.routes(r, routes, tokens, false);
    operands.relu2_experts(bank, p);
    if (y.dtype != DType::FP32) throw std::invalid_argument("routed_relu2: expected FP32 output");
    operands.output(y, hidden, tokens, MoeEpilogue::Write);
    auto scope   = ws.scope();
    auto scratch = ws.alloc_bytes(bytes);
    operands.workspace(scratch);
    operands.finish();
    auto* a       = static_cast<float*>(scratch.data);
    auto* partial = a + std::min(tokens, chunk) * routes * intermediate;
    for (std::size_t t = 0; t < std::size_t(tokens); t += chunk) {
        const auto n    = unsigned(std::min<std::size_t>(tokens - t, chunk));
        const auto* ids = static_cast<const int*>(r.ids.data) + t * routes;
        project<true><<<dim3(intermediate / warps, n * routes), 32 * warps, 0, exec.stream()>>>(
            matrix(bank.gate_up), ids, static_cast<const __nv_bfloat16*>(x.data) + t * hidden, a,
            partial, p.clamp_scale, p.experts);
        CUDA_CHECK(cudaGetLastError());
        project<false><<<dim3(hidden / warps, n * routes), 32 * warps, 0, exec.stream()>>>(
            matrix(bank.down), ids, nullptr, a, partial, p.clamp_scale, p.experts);
        CUDA_CHECK(cudaGetLastError());
        combine<<<dim3(hidden / 256, n), 256, 0, exec.stream()>>>(
            partial, static_cast<const float*>(r.coefficients.data) + t * routes,
            static_cast<float*>(y.data) + t * hidden);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops
