#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"

namespace ninfer::ops {

/**
 * scores[n,t] = sum_k W[n,k] * hidden[k,t], published in FP32.
 *
 * hidden is contiguous BF16 [K,T], T > 0. W is contiguous BF16 [N,K]. scores is contiguous
 * FP32 [N,T]. All three are 16-byte aligned and belong to execution.device(). Products of the
 * represented inputs accumulate in FP32; no BF16 boundary lies between them and the output.
 *
 * Supports registered geometries. Unsupported combinations throw.
 *
 * Overwrites every score and preserves the inputs. scores overlaps neither hidden nor W.
 * There is no bias, workspace, persistent state or hidden allocation.
 */
void linear_scores(const Tensor& hidden, const Weight& head, Tensor& scores,
                   CudaExecutionView execution);

} // namespace ninfer::ops
