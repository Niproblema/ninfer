#include "ops/moe/operands.h"
#include "ops/moe/topk_sigmoid_route/finish.cuh"
#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
using namespace detail;
constexpr int H = 3072, L = 768, E = 512, K = 10;

struct Logits {
    float* data;

    __device__ void store(int row, int token, float value) const {
        data[std::size_t(token) * E + row] = value;
    }
};

template <int Width, class Output>
void project(const Tensor& x, const Weight& w, Output out, cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    const LinearIdentityEpilogue identity{};
    if (p.tokens == 1) {
        using Gemv =
            Bf16A16GemvSchedule<4, Width == H ? 4 : 1, 1, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>;
        launch_bf16_a16_gemv<Bf16ScheduleInstance<Gemv, Width>>(p, out, identity, stream);
    } else if (p.tokens <= 16) {
        using Small = Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>;
        launch_bf16_a16_sliced_k_mma<Bf16ScheduleInstance<Small, Width>>(p, out, identity, stream);
    } else {
        using Large = Bf16ScheduleInstance<Bf16A16MmaR64T32K64S3, Width>;
        launch_bf16_a16_mma<Large>(p, out, identity, stream);
    }
}

__global__ void select_routes(const float* logits, moe_cuda::RouteOutput out) {
    const int token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (token >= out.tokens) return;
    const auto* row = logits + std::size_t(token) * E;
    moe_cuda::finish_route<E, K, true>(out, token, [&](int expert) { return row[expert]; });
}

constexpr int threads = 256;

__global__ void normalize(const float* z, const __nv_bfloat16* gain, float epsilon,
                          __nv_bfloat16* normalized) {
    __shared__ float sums[threads / 32], inverse;
    const auto offset = std::size_t(blockIdx.x) * L;
    float values[L / threads], sum = 0;
#pragma unroll
    for (int i = 0; i < L / threads; ++i) {
        values[i] = z[offset + i * threads + threadIdx.x];
        sum       = fmaf(values[i], values[i], sum);
    }
    const float total = common::block_reduce_sum<threads>(sum, sums);
    if (!threadIdx.x) inverse = rsqrtf(total / L + epsilon);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < L / threads; ++i) {
        const int col            = i * threads + threadIdx.x;
        normalized[offset + col] = __float2bfloat16_rn(values[i] * inverse * float(gain[col]));
    }
}

void dimensions(int latent, int hidden, int first, int last) {
    validate_interval(first, last);
    if (latent != L || hidden != H)
        throw std::invalid_argument("latent MoE: unsupported projection dimensions");
}
} // namespace

std::size_t latent_sigmoid_route_workspace_capacity_bytes(const LatentRouteProfile& p, int first,
                                                          int last) {
    dimensions(p.latent, p.route.hidden, first, last);
    if (p.route.experts != E || p.route.top_k != K || !std::isfinite(p.scale) || p.scale <= 0)
        throw std::invalid_argument("latent_sigmoid_route: invalid expert profile or scale");
    return std::size_t(last) * E * sizeof(float);
}

void latent_sigmoid_route(const Tensor& x, const LatentRouteProfile& p, const Weight& gate,
                          const Tensor& bias, const Weight& down, ExpertRoutes& routes,
                          Tensor& latent, MoeTokenValidity validity, MemoryArena& ws,
                          CudaExecutionView exec) {
    detail::MoeOperands operands("latent_sigmoid_route", exec);
    const int tokens = operands.input(x, H);
    const auto bytes = latent_sigmoid_route_workspace_capacity_bytes(p, tokens, tokens);
    operands.validity(validity, tokens);
    operands.sigmoid_control(gate, p.route);
    operands.coefficient(bias, E, false);
    operands.matrix(down, L, H, QType::BF16);
    operands.routes(routes, K, tokens, true);
    if (latent.dtype != DType::BF16)
        throw std::invalid_argument("latent_sigmoid_route: expected BF16 latent");
    operands.output(latent, L, tokens, MoeEpilogue::Write);
    auto scope         = ws.scope();
    const auto scratch = ws.alloc_bytes(bytes);
    operands.workspace(scratch);
    operands.finish();

    auto* scores = static_cast<float*>(scratch.data);
    project<H>(x, gate, Logits{scores}, exec.stream());
    const detail::moe_cuda::RouteOutput out{static_cast<const float*>(bias.data),
                                            static_cast<int*>(routes.ids.data),
                                            static_cast<float*>(routes.coefficients.data),
                                            tokens,
                                            p.scale,
                                            0.F,
                                            detail::moe_cuda::token_validity(validity)};
    select_routes<<<common::div_up(tokens, 4), 128, 0, exec.stream()>>>(scores, out);
    CUDA_CHECK(cudaGetLastError());
    project<H>(x, down, detail::LinearBf16Output{static_cast<__nv_bfloat16*>(latent.data), L},
               exec.stream());
}

std::size_t latent_rms_project_workspace_capacity_bytes(int latent, int hidden, int first,
                                                        int last) {
    dimensions(latent, hidden, first, last);
    return std::size_t(last) * L * sizeof(__nv_bfloat16);
}

void latent_rms_project(const Tensor& z, const Tensor& gain, float epsilon, const Weight& up,
                        Tensor& y, MemoryArena& ws, CudaExecutionView exec) {
    const int tokens = z.ne[1];
    const auto bytes =
        latent_rms_project_workspace_capacity_bytes(z.ne[0], y.ne[0], tokens, tokens);
    if (!std::isfinite(epsilon) || epsilon <= 0 || y.dtype != DType::BF16)
        throw std::invalid_argument("latent_rms_project: invalid epsilon or output format");
    detail::MoeOperands operands("latent_rms_project", exec);
    operands.input_tensor(z, DType::FP32, {L, tokens}, "contributions");
    operands.input_tensor(gain, DType::BF16, {L}, "gain");
    operands.matrix(up, H, L, QType::BF16);
    operands.output(y, H, tokens, MoeEpilogue::Write);
    auto scope         = ws.scope();
    const auto scratch = ws.alloc_bytes(bytes);
    operands.workspace(scratch);
    operands.finish();

    normalize<<<tokens, threads, 0, exec.stream()>>>(
        static_cast<const float*>(z.data), static_cast<const __nv_bfloat16*>(gain.data), epsilon,
        static_cast<__nv_bfloat16*>(scratch.data));
    CUDA_CHECK(cudaGetLastError());
    project<L>(Tensor(scratch, DType::BF16, {L, tokens}), up,
               detail::LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), H}, exec.stream());
}
} // namespace ninfer::ops
