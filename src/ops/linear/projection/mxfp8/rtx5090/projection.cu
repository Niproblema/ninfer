#include "ops/linear/projection/mxfp8/launch.cuh"
#include <array>
#include <limits>

namespace ninfer::ops::detail {
namespace {
template <int K>
constexpr std::array<Mxfp8LinearRoute, 3> routes{
    {{1,
      mxfp8_linear_sliced<
          NativeFp8ScheduleInstance<NativeFp8A16SlicedKSchedule<8, 1, 8, 128, 2>, K>>,
      Mxfp8LinearCompute::A16},
     {16,
      mxfp8_linear_sliced<
          NativeFp8ScheduleInstance<NativeFp8A16SlicedKSchedule<16, 16, 4, 128, 2>, K>>,
      Mxfp8LinearCompute::A16},
     {std::numeric_limits<int>::max(),
      mxfp8_linear_mma<NativeFp8ScheduleInstance<NativeFp8MmaSchedule<64, 64, 128, 32, 16, 2>, K>>,
      Mxfp8LinearCompute::A16}}};
} // namespace

// Both policies preserve BF16 activations on this target.
const Mxfp8LinearShape kMxfp8N256K3072{256, 3072, routes<3072>, routes<3072>};
const Mxfp8LinearShape kMxfp8N512K3072{512, 3072, routes<3072>, routes<3072>};
const Mxfp8LinearShape kMxfp8N4096K3072{4096, 3072, routes<3072>, routes<3072>};
const Mxfp8LinearShape kMxfp8N3072K4096{3072, 4096, routes<4096>, routes<4096>};
} // namespace ninfer::ops::detail
