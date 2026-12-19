#include "ninfer/ops/wide_residual.h"
#include "ops/common/host/operands.h"
#include "ops/common/cuda/reduce.cuh"
#include <cuda_bf16.h>
#include <cmath>

namespace ninfer::ops {
namespace {
using B         = __nv_bfloat16;
constexpr int H = 3072, S = 3, threads = 256;

struct Reader {
    const B *logits, *gain;
    B* output;
};

struct Args {
    B* streams;
    const B *value, *extra, *write, *retention;
    float forget, eps;
    Reader reads[2];
};

__device__ float sigmoid(float x) { return 1.F / (1.F + expf(-x)); }

__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <bool Init, int N>
__global__ void wide(Args p) {
    constexpr int width = H / threads;
    const int tid       = threadIdx.x;
    const auto offset   = std::size_t(blockIdx.x) * H;
    __shared__ float write[S], retain[S], read[N][S], sums[N][threads / 32], inverse[N];
    if (tid < S) {
        if constexpr (!Init) {
            write[tid]  = 2.F * sigmoid(float(p.write[tid]));
            retain[tid] = fmaf(-p.forget, sigmoid(-float(p.retention[tid])), 1.F);
        }
#pragma unroll
        for (int r = 0; r < N; ++r) read[r][tid] = rounded(sigmoid(float(p.reads[r].logits[tid])));
    }
    __syncthreads();
    float mix[N][width], ss[N] = {};
#pragma unroll
    for (int j = 0; j < width; ++j) {
        const int col = tid + j * threads;
        float update  = float(p.value[offset + col]);
        if (p.extra) update += float(p.extra[offset + col]);
        float acc[N] = {};
#pragma unroll
        for (int s = 0; s < S; ++s) {
            auto& dst = p.streams[offset * S + s * H + col];
            if constexpr (Init)
                dst = p.value[offset + col];
            else
                dst = __float2bfloat16_rn(fmaf(update, write[s], float(dst) * retain[s]));
#pragma unroll
            for (int r = 0; r < N; ++r) acc[r] = fmaf(read[r][s], float(dst), acc[r]);
        }
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const float x = mix[r][j] = rounded(acc[r]);
            ss[r]                     = fmaf(x, x, ss[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < N; ++r) {
        const float total = common::block_reduce_sum<threads>(ss[r], sums[r]);
        if (!tid) inverse[r] = rsqrtf(total / H + p.eps);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < N; ++r) {
#pragma unroll
        for (int j = 0; j < width; ++j) {
            const int col = tid + j * threads;
            p.reads[r].output[offset + col] =
                __float2bfloat16_rn(mix[r][j] * inverse[r] * float(p.reads[r].gain[col]));
        }
    }
}

template <bool Init>
void launch(Tensor& streams, const Tensor& value, const WideResidualUpdate* u,
            std::span<const WideResidualRead> reads, float eps, CudaExecutionView exec) {
    namespace op        = common::operand;
    constexpr auto name = "wide_residual";
    const int tokens    = streams.ne[2];
    if (exec.device().type() != DeviceType::CUDA || exec.multiprocessor_count() <= 0 ||
        tokens <= 0 || reads.empty() || reads.size() > 2 || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("wide_residual: invalid execution, dimensions or epsilon");
    op::tensor(streams, DType::BF16, {H, S, tokens}, 2, name, "streams", exec.device());
    std::array<op::Range, 3> outputs{op::range(streams, name)};
    for (std::size_t i = 0; i < reads.size(); ++i) {
        op::tensor(reads[i].output, DType::BF16, {H, tokens}, 2, name, "output", exec.device());
        outputs[i + 1] = op::range(reads[i].output, name);
    }
    op::disjoint(outputs, name);
    auto input = [&](const Tensor& x, std::initializer_list<int> dims, const char* label) {
        op::tensor(x, DType::BF16, dims, 2, name, label, exec.device());
        for (auto dst : outputs) op::disjoint(dst, op::range(x, name), name);
        return static_cast<const B*>(x.data);
    };
    Args p{};
    p.streams = static_cast<B*>(streams.data);
    p.eps     = eps;
    p.value   = input(value, {H, tokens}, "value");
    if constexpr (!Init) {
        if (!(u->max_forget >= 0 && u->max_forget <= 1))
            throw std::invalid_argument("wide_residual: invalid max_forget");
        p.forget    = u->max_forget;
        p.write     = input(u->write_logits, {S}, "write logits");
        p.retention = input(u->retention_logits, {S}, "retention logits");
        if (u->extra.data) p.extra = input(u->extra, {H, tokens}, "extra");
    }
    for (std::size_t i = 0; i < reads.size(); ++i) {
        const auto& r = reads[i];
        p.reads[i]    = {input(r.logits, {S}, "read logits"), input(r.gain, {H}, "gain"),
                         static_cast<B*>(r.output.data)};
    }
    if (reads.size() == 1)
        wide<Init, 1><<<tokens, threads, 0, exec.stream()>>>(p);
    else
        wide<Init, 2><<<tokens, threads, 0, exec.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void wide_residual_init(const Tensor& embedding, Tensor& streams,
                        std::span<const WideResidualRead> reads, float eps,
                        CudaExecutionView exec) {
    launch<true>(streams, embedding, nullptr, reads, eps, exec);
}

void wide_residual_update(Tensor& streams, const WideResidualUpdate& update,
                          std::span<const WideResidualRead> reads, float eps,
                          CudaExecutionView exec) {
    launch<false>(streams, update.value, &update, reads, eps, exec);
}
} // namespace ninfer::ops
