#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include <span>

namespace ninfer::ops {

struct WideResidualRead {
    Tensor logits, gain, output;
};

struct WideResidualUpdate {
    Tensor write_logits, retention_logits, value;
    Tensor extra{}; // Optional second contribution, added in FP32 before gating.
    float max_forget;
};

// Contiguous BF16 streams [H,3,T], T>0. Initialize by broadcasting embedding
// [H,T], or update each stream in place with BF16(retain*stream + write*(value+extra)).
// retain = 1-max_forget*sigmoid(-retention_logit), write = 2*sigmoid(write_logit).
// Each of one or two reads forms BF16(sum_s BF16(sigmoid(logit_s))*stream_s)
// from the new streams and writes its BF16 RMSNorm with gain[H] and positive
// finite epsilon. FP32 arithmetic. All logits are BF16 [3], max_forget in [0,1].
// Updates and read outputs are [H,T]. Writable ranges must be mutually disjoint
// and separate from inputs. No scratch. All tensors on the execution device.
void wide_residual_init(const Tensor& embedding, Tensor& streams,
                        std::span<const WideResidualRead> reads, float epsilon, CudaExecutionView);
void wide_residual_update(Tensor& streams, const WideResidualUpdate& update,
                          std::span<const WideResidualRead> reads, float epsilon,
                          CudaExecutionView);
} // namespace ninfer::ops
