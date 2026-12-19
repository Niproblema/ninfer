#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

using LinearScoresLaunch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

[[nodiscard]] LinearScoresLaunch select_linear_scores(int rows, int k, int tokens);
[[nodiscard]] LinearScoresLaunch select_scores_n262144_k3072(int tokens);

} // namespace ninfer::ops::detail
