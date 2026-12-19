#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#include "ops/linear/scores/dispatch.h"

namespace ninfer::ops::detail {
namespace {

template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 3072>;

using Gemv =
    StaticK<Bf16A16GemvSchedule<4, 4, 1, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Sliced8   = StaticK<Bf16A16SlicedKMmaSchedule<32, 8, 4, 64, 2, Cache::cg, Cache::cg, 1, 1>>;
using Sliced16  = StaticK<Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2, Cache::cg, Cache::cg, 1, 1,
                                                    Bf16MmaRaster::TokenFast>>;
using Sliced32  = StaticK<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2, Cache::cg, Cache::cg, 1, 1,
                                                    Bf16MmaRaster::TokenFast>>;
using TmaR64T32 = StaticK<Bf16A16TmaMmaSchedule<64, 32, 128, 32, 16, 2, 1>>;
using TmaR128T64 =
    StaticK<Bf16A16TmaMmaSchedule<128, 64, 128, 32, 32, 2, 1, Bf16MmaRaster::TokenFast, 1, 2>>;

LinearFp32Output output(Tensor& scores, const Weight& w) {
    return {static_cast<float*>(scores.data), w.n};
}

void gemv(const Tensor& x, const Weight& w, Tensor& scores, cudaStream_t stream) {
    launch_bf16_a16_gemv<Gemv>(bf16_a16_operands(x, w), output(scores, w), LinearIdentityEpilogue{},
                               stream);
}

template <class Schedule>
void sliced(const Tensor& x, const Weight& w, Tensor& scores, cudaStream_t stream) {
    launch_bf16_a16_sliced_k_mma<Schedule>(bf16_a16_operands(x, w), output(scores, w),
                                           LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void tma(const Tensor& x, const Weight& w, Tensor& scores, cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(bf16_a16_operands(x, w), output(scores, w),
                                      LinearIdentityEpilogue{}, stream);
}

} // namespace

LinearScoresLaunch select_scores_n262144_k3072(int tokens) {
    if (tokens == 1) return gemv;
    if (tokens <= 8) return sliced<Sliced8>;
    if (tokens <= 16) return sliced<Sliced16>;
    if (tokens <= 32) return sliced<Sliced32>;
    if (tokens <= 64) return tma<TmaR64T32>;
    return tma<TmaR128T64>;
}

} // namespace ninfer::ops::detail
