#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_cuda {
struct RouteOutput {
    const float* bias;
    int* ids;
    float* coefficients;
    int tokens;
    float scale, epsilon;
    TokenValidity validity;
};

template <int E, int K, bool ExactNormalization = false, class LoadLogit>
__device__ __forceinline__ void finish_route(RouteOutput out, int token, LoadLogit load_logit) {
    static_assert(E % 32 == 0 && K <= 32 && K <= E);
    constexpr unsigned warp_mask = 0xffffffff;
    const int lane               = threadIdx.x & 31;
    const auto offset            = std::int64_t(token) * K;
    if (!out.validity.contains(token)) {
        if (lane < K) {
            out.ids[offset + lane]          = -1;
            out.coefficients[offset + lane] = 0.0f;
        }
        return;
    }

    unsigned keys[E / 32];
    float probabilities[E / 32];
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        const int expert    = j * 32 + lane;
        const float logit   = load_logit(expert);
        const float exp_abs = expf(-fabsf(logit));
        probabilities[j]    = (logit < 0.0f ? exp_abs : 1.0f) / (1.0f + exp_abs);
        keys[j]             = common::ordered_score_bits(probabilities[j] + out.bias[expert]);
    }

    float numerator = 0.0f, denominator = out.epsilon;
    int chosen = -1;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        unsigned local_key      = keys[0];
        int slot                = 0;
        float local_probability = probabilities[0];
#pragma unroll
        for (int j = 1; j < E / 32; ++j) {
            const bool better = keys[j] > local_key;
            local_key         = max(local_key, keys[j]);
            if (better) {
                slot              = j;
                local_probability = probabilities[j];
            }
        }
        const unsigned key = __reduce_max_sync(warp_mask, local_key);
        const int selected =
            __reduce_min_sync(warp_mask, local_key == key ? slot * 32 + lane : INT_MAX);
        const float probability = __shfl_sync(warp_mask, local_probability, selected & 31);
        denominator += probability;
        if (lane == k) {
            chosen    = selected;
            numerator = probability;
        }
#pragma unroll
        for (int j = 0; j < E / 32; ++j)
            if (selected == j * 32 + lane) keys[j] = 0;
    }
    // With no epsilon all selected logits can underflow. In that range sigmoid(x)
    // equals exp(x) to FP32 precision. Rescale before dividing to retain ratios.
    if constexpr (ExactNormalization) {
        if (denominator < 0x1p-126f) {
            const float logit = lane < K ? load_logit(chosen) : -INFINITY;
            numerator         = expf(logit - common::warp_max(logit));
            denominator       = common::warp_sum(numerator);
        }
    }
    if (lane < K) {
        out.ids[offset + lane]          = chosen;
        out.coefficients[offset + lane] = (numerator / denominator) * out.scale;
    }
}

} // namespace ninfer::ops::detail::moe_cuda
