#include "ninfer/ops/linear_scores.h"

#include "core/platform.h"
#include "ops/common/host/operands.h"
#include "ops/linear/common/operands.h"
#include "ops/linear/scores/dispatch.h"

#include <array>
#include <stdexcept>

namespace ninfer::ops {
namespace detail {

LinearScoresLaunch select_linear_scores(int rows, int k, int tokens) {
    if (tokens <= 0) throw std::invalid_argument("linear_scores: T must be positive");
#if NINFER_TARGET_RTX5090
    if (rows == 262144 && k == 3072) return select_scores_n262144_k3072(tokens);
#endif
    throw std::invalid_argument("linear_scores: unsupported shape");
}

} // namespace detail

void linear_scores(const Tensor& hidden, const Weight& head, Tensor& scores,
                   CudaExecutionView execution) {
    constexpr const char* op = "linear_scores";
    namespace operand        = common::operand;
    const auto launch        = detail::select_linear_scores(head.n, head.k, hidden.ne[1]);
    detail::validate_bf16_projection(hidden, head, {}, nullptr, execution, op);
    operand::tensor(scores, DType::FP32, {head.n, hidden.ne[1]}, 16, op, "scores",
                    execution.device());
    const auto destination = operand::range(scores, op);
    operand::disjoint(destination, operand::range(hidden, op), op);
    operand::disjoint(destination, operand::range(head.qdata, std::size_t(head.n) * head.k * 2, op),
                      op);
    launch(hidden, head, scores, execution.stream());
}

} // namespace ninfer::ops
