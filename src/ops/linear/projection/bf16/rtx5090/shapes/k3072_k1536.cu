#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"
#include "ops/linear/kernels/bf16/bf16_instances.cuh"

namespace ninfer::ops::detail {
namespace {
template <int K, int WarpsPerRow>
Bf16Launch select(int tokens) {
    using Gemv =
        Bf16A16GemvSchedule<4, WarpsPerRow, 1, 8, 4, Bf16ActivationAccess::Direct,
                            Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>;
    using Small = Bf16A16SlicedKMmaSchedule<16, 8, 4, 64, 2>;
    if (tokens == 1) return launch_bf16_gemv<Bf16ScheduleInstance<Gemv, K>>;
    // The control projections include 4, 24 and 72 output rows.
    if (tokens <= 16)
        return launch_bf16_sliced_k_mma<Bf16RowTailSchedule<Bf16ScheduleInstance<Small, K>>>;
    return launch_bf16_mma<Bf16RowTailSchedule<Bf16ScheduleInstance<Bf16A16MmaR64T32K64S3, K>>>;
}
} // namespace

Bf16Launch select_bf16_k3072(std::int32_t tokens) { return select<3072, 4>(tokens); }

Bf16Launch select_bf16_n3072_k1536(std::int32_t tokens) { return select<1536, 2>(tokens); }
} // namespace ninfer::ops::detail
