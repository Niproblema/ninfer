#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

// One sequence of T>0 tokens. Contiguous BF16 post-convolution SiLU q[K,H,T],
// k[K,R,H,T], v[V,R,H,T], beta logits[R,H,T], decay logits[H,T], A_log and
// dt_bias[H], gate[V,H,T], gain[V,H]. H=24, R=3, K=128, V=64.
struct DeltaProductInputs {
    Tensor q, k, v, beta, decay, a_log, dt_bias, gate, gain;
};

// In-place contiguous FP32 state [K,V,H]. Decay once per token by
// exp(-exp(A_log)*softplus(decay+dt_bias)). For each r in order, update
// S += sigmoid(beta_r)*(v_r-S*k_r)*k_r^T, treating S as V by K.
// Normalize each q and k by sqrt(sum(x^2)+1e-6) before use. After the last
// update, gate BF16(S*q/sqrt(K)) with SiLU(gate), then apply per-head
// RMSNorm(gain,epsilon) to produce contiguous BF16 output[V,H,T].
// Positive finite epsilon. State and output disjoint from each other and inputs.
// All tensors on the execution device. No scratch.
void gated_delta_product(const DeltaProductInputs&, Tensor& state, Tensor& output, float epsilon,
                         CudaExecutionView);
} // namespace ninfer::ops
