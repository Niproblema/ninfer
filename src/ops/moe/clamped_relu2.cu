#include "ops/moe/operands.h"
#include "ops/linear/kernels/mxfp8/operands.h"
#include "ops/linear/kernels/fp8/native_a16.cuh"
#include "ops/linear/kernels/fp8/native_a16_sliced_k.cuh"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
using namespace detail;
constexpr int hidden = 3072;

struct ClampedRelu2 {
    float scale;

    __device__ float apply(int, int, float sum) const {
        // Preserve the projection rounding boundary without storing preactivations.
        const float x = __bfloat162float(__float2bfloat16_rn(sum));
        if (x <= 0.F) return 0.F;
        const float a = scale * tanhf(x / scale);
        return a * a;
    }
};

template <int K, class Epilogue>
void project(const Tensor& x, const Weight& w, Tensor& y, Epilogue op, cudaStream_t stream) {
    const auto p = mxfp8_a16_operands(x, w);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), w.n};
    if (p.tokens == 1) {
        using Decode = NativeFp8A16SlicedKSchedule<8, 1, 8, 128, 2>;
        launch_native_fp8_a16_sliced_k<NativeFp8ScheduleInstance<Decode, K>>(p, out, op, stream);
    } else if (p.tokens <= 16) {
        using Small = NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>;
        launch_native_fp8_a16_sliced_k<NativeFp8ScheduleInstance<Small, K>>(p, out, op, stream);
    } else {
        using Large = NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>;
        launch_native_fp8_a16_mma<NativeFp8ScheduleInstance<Large, K>>(p, out, op, stream);
    }
}
} // namespace

std::size_t clamped_relu2_workspace_capacity_bytes(const ClampedRelu2Profile& p, int first,
                                                   int last) {
    detail::validate_interval(first, last);
    if (p.hidden != hidden || (p.intermediate != 4096 && p.intermediate != 12288) ||
        !std::isfinite(p.clamp_scale) || p.clamp_scale <= 0)
        throw std::invalid_argument("clamped_relu2: invalid dimensions or clamp scale");
    return std::size_t(last) * p.intermediate * sizeof(__nv_bfloat16);
}

void clamped_relu2(const Tensor& x, const ClampedRelu2Profile& p, const Weight& w1,
                   const Weight& w2, Tensor& y, MemoryArena& ws, CudaExecutionView exec) {
    detail::MoeOperands operands("clamped_relu2", exec);
    const int tokens = operands.input(x, hidden);
    const auto bytes = clamped_relu2_workspace_capacity_bytes(p, tokens, tokens);
    operands.matrix(w1, p.intermediate, hidden, QType::MXFP8);
    operands.matrix(w2, hidden, p.intermediate, QType::MXFP8);
    if (y.dtype != DType::BF16) throw std::invalid_argument("clamped_relu2: expected BF16 output");
    operands.output(y, hidden, tokens, MoeEpilogue::Write);
    auto scope         = ws.scope();
    const auto scratch = ws.alloc_bytes(bytes);
    operands.workspace(scratch);
    operands.finish();

    Tensor activation(scratch, DType::BF16, {p.intermediate, tokens});
    project<hidden>(x, w1, activation, ClampedRelu2{p.clamp_scale}, exec.stream());
    if (p.intermediate == 4096)
        project<4096>(activation, w2, y, detail::LinearIdentityEpilogue{}, exec.stream());
    else
        project<12288>(activation, w2, y, detail::LinearIdentityEpilogue{}, exec.stream());
}
} // namespace ninfer::ops
