#include "ninfer/ops/sparse_mqa.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/quant/fp8.cuh"
#include <cub/block/block_scan.cuh>
#include <algorithm>

namespace ninfer::ops {
namespace {
namespace op      = common::operand;
using B           = __nv_bfloat16;
using Byte        = std::uint8_t;
constexpr int top = 2048, D = 256, heads = 16, chunk = 16, threads = 256;
constexpr auto name = "sparse_mqa";

int scored_tokens(int tokens, int context) { return std::clamp(context - top, 0, tokens); }

struct Operands {
    Device device;
    op::Range dst, scratch{};

    Operands(const Tensor& out, DType type, std::initializer_list<int> shape,
             CudaExecutionView exec)
        : device(exec.device()) {
        if (device.type() != DeviceType::CUDA || exec.multiprocessor_count() <= 0)
            throw std::invalid_argument("sparse_mqa: invalid execution");
        op::tensor(out, type, shape, type == DType::BF16 ? 2 : 4, name, "output", device);
        dst = op::range(out, name);
    }

    void input(const Tensor& x, DType type, std::initializer_list<int> shape,
               const char* label) const {
        op::tensor(x, type, shape, type == DType::BF16 ? 2 : 4, name, label, device);
        op::disjoint(dst, op::range(x, name), name);
        op::disjoint(scratch, op::range(x, name), name);
    }
};

template <int Groups>
struct Row {
    Byte codes[128 * Groups];
    float scale[Groups];

    __device__ float at(int i) const { return common::decode_e4m3(codes[i]) * scale[i / 128]; }
};

static_assert(sizeof(Row<1>) == 132 && sizeof(Row<4>) == 528);

template <int G>
__global__ void pack(const B* x, const B* v, Row<G>* rows, int n) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * (8 / G) + warp / G, group = warp % G;
    if (row >= n) return;
    const B* src =
        (group >= 2 ? v : x) + std::size_t(row) * (G == 1 ? 128 : 256) + (group % 2) * 128;
    float values[4], amax = 0.F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = float(src[lane + 32 * i]);
        amax      = fmaxf(amax, fabsf(values[i]));
    }
    amax = common::warp_max(amax);
    // Packed rows store FP32 scales. Round a positive subnormal quotient
    // up to the smallest normal power of two, even below the UE8M0 range.
    const auto quant = common::fp8_ue8m0_scale(fmaxf(amax, 448.F * 0x1p-126F));
    if (!lane) rows[row].scale[group] = amax == 0 ? 0.F : common::ue8m0_to_float(quant.scale);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        rows[row].codes[group * 128 + lane + 32 * i] =
            common::fp8_quant_code(values[i], amax == 0 ? 0.F : quant.inverse_scale);
}

__global__ void score(const Row<1>* q, const Row<1>* keys, const B* weights, unsigned* scores,
                      int context, int prefix) {
    const int lane = threadIdx.x % 32, t = blockIdx.y, pos = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos > prefix + t) return;
    float dots[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        const float k = keys[pos].at(col);
#pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] = fmaf(q[t * 4 + h].at(col), k, dots[h]);
    }
    float total = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h)
        total = fmaf(float(weights[t * 4 + h]), fmaxf(common::warp_sum(dots[h]), 0.F), total);
    // The positive common scale cannot affect ranking.
    if (!lane) scores[t * context + pos] = common::ordered_score_bits(total);
}

// All causal positions fit in the index. Emit the whole dense prefix in one launch.
__global__ void dense_ids(int* ids, int prefix) {
    const int t = blockIdx.x, n = prefix + t + 1;
    for (int i = threadIdx.x; i < top; i += threads) ids[t * top + i] = i < n ? i : -1;
}

// Find the exact FP32 cutoff one byte at a time. Compact strictly larger
// scores first, then the earliest positions tied at the cutoff.
__global__ void select_ids(const unsigned* scores, int* ids, int context, int prefix) {
    const int t = blockIdx.x, n = prefix + t + 1, tid = threadIdx.x;
    ids += t * top;
    scores += t * context;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int hist[256], rank;
    __shared__ unsigned cutoff;
    if (!tid) {
        rank   = top;
        cutoff = 0;
    }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid]             = 0;
        const unsigned target = cutoff;
        const int wanted      = rank;
        __syncthreads();
        for (int i = tid; i < n; i += threads) {
            const auto key = scores[i];
            if ((key & mask) == target) atomicAdd(&hist[255 - ((key >> shift) & 255)], 1);
        }
        __syncthreads();
        int above;
        const int count = hist[tid];
        Scan(tmp).ExclusiveSum(count, above);
        if (above < wanted && above + count >= wanted) {
            cutoff = target | (unsigned(255 - tid) << shift);
            rank   = wanted - above;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned threshold = cutoff;
    int greater = 0, equal = top - rank;
    // Two 16-bit counters are enough per 256-position tile.
    for (int i = tid; i - tid < n; i += threads) {
        const unsigned key = i < n ? scores[i] : 0;
        const int flag     = i >= n ? 0 : key > threshold ? 1 : key == threshold ? 65536 : 0;
        int offset, total;
        Scan(tmp).ExclusiveSum(flag, offset, total);
        if (flag == 1) ids[greater + (offset & 65535)] = i;
        if (flag == 65536 && equal + (offset >> 16) < top) ids[equal + (offset >> 16)] = i;
        greater += total & 65535;
        equal += total >> 16;
        __syncthreads();
    }
}

__global__ void attend(const B* q, const Row<4>* kv, const int* ids, B* y, int prefix) {
    const int t = blockIdx.x / heads, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::size_t(blockIdx.x) * D;
    float query[8], acc[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = float(q[base + lane + 32 * i]);
    float maximum = -CUDART_INF_F, sum = 0;
    for (int j = warp; j < min(top, prefix + t + 1); j += 8) {
        const int pos = ids[t * top + j];
        if (unsigned(pos) > unsigned(prefix + t)) continue;
        const auto& row = kv[pos];
        float dot       = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(query[i], row.at(lane + 32 * i), dot);
        const float logit = common::warp_sum(dot) / 16.F;
        const float next = fmaxf(maximum, logit), a = expf(maximum - next), b = expf(logit - next);
        sum     = sum * a + b;
        maximum = next;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(b, row.at(D + lane + 32 * i), acc[i] * a);
    }
    __shared__ float maxima[8], denom[8], partial[8][D];
    if (!lane) {
        maxima[warp] = maximum;
        denom[warp]  = sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[warp][lane + 32 * i] = acc[i];
    __syncthreads();
    float peak = maxima[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
    float numerator = 0, denominator = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w = expf(maxima[i] - peak);
        numerator     = fmaf(w, partial[i][threadIdx.x], numerator);
        denominator   = fmaf(w, denom[i], denominator);
    }
    y[base + threadIdx.x] = __float2bfloat16_rn(numerator / denominator);
}
} // namespace

void pack_sparse_index(const Tensor& x, Tensor& packed, CudaExecutionView exec) {
    const int n = x.ne[1];
    if (n < 1 || n > 4 * (1 << 20))
        throw std::invalid_argument("pack_sparse_index: invalid extent");
    Operands args(packed, DType::U8, {132, n}, exec);
    args.input(x, DType::BF16, {128, n}, "index");
    pack<1><<<(n + 7) / 8, threads, 0, exec.stream()>>>(static_cast<const B*>(x.data), nullptr,
                                                        static_cast<Row<1>*>(packed.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void pack_sparse_kv(const Tensor& k, const Tensor& v, Tensor& packed, CudaExecutionView exec) {
    const int n = k.ne[1];
    if (n < 1 || n > (1 << 20)) throw std::invalid_argument("pack_sparse_kv: invalid extent");
    Operands args(packed, DType::U8, {528, n}, exec);
    args.input(k, DType::BF16, {D, n}, "key");
    args.input(v, DType::BF16, {D, n}, "value");
    pack<4><<<(n + 1) / 2, threads, 0, exec.stream()>>>(static_cast<const B*>(k.data),
                                                        static_cast<const B*>(v.data),
                                                        static_cast<Row<4>*>(packed.data), n);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t sparse_index_workspace_capacity_bytes(int tokens, int context) {
    if (tokens < 1 || tokens > context || context > (1 << 20))
        throw std::invalid_argument("sparse_index: invalid extent");
    const int scored = scored_tokens(tokens, context);
    return sizeof(unsigned) * std::min(chunk, scored) * context;
}

void sparse_index(const Tensor& q, const Tensor& k, const Tensor& weights, Tensor& ids,
                  MemoryArena& ws, CudaExecutionView exec) {
    const int t = weights.ne[1], c = k.ne[1];
    const auto bytes = sparse_index_workspace_capacity_bytes(t, c);
    Operands args(ids, DType::I32, {top, t}, exec);
    auto scope       = ws.scope();
    unsigned* scores = nullptr;
    if (bytes) {
        const auto s = ws.alloc_bytes(bytes);
        op::device(s.device, exec.device(), name, "workspace");
        args.scratch = op::range(s.data, s.bytes, name);
        op::disjoint(args.scratch, args.dst, name);
        scores = static_cast<unsigned*>(s.data);
    }
    args.input(q, DType::U8, {132, 4 * t}, "q");
    args.input(k, DType::U8, {132, c}, "k");
    args.input(weights, DType::BF16, {4, t}, "weights");
    const int dense = t - scored_tokens(t, c);
    if (dense) {
        dense_ids<<<dense, threads, 0, exec.stream()>>>(static_cast<int*>(ids.data), c - t);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int i = dense; i < t; i += chunk) {
        const int count = std::min(chunk, t - i), prefix = c - t + i;
        score<<<dim3((prefix + count + 7) / 8, count), threads, 0, exec.stream()>>>(
            static_cast<const Row<1>*>(q.data) + 4 * i, static_cast<const Row<1>*>(k.data),
            static_cast<const B*>(weights.data) + 4 * i, scores, c, prefix);
        CUDA_CHECK(cudaGetLastError());
        select_ids<<<count, threads, 0, exec.stream()>>>(
            scores, static_cast<int*>(ids.data) + std::size_t(i) * top, c, prefix);
        CUDA_CHECK(cudaGetLastError());
    }
}

void sparse_mqa(const Tensor& q, const Tensor& kv, const Tensor& ids, Tensor& output,
                CudaExecutionView exec) {
    const int t = q.ne[2], c = kv.ne[1];
    (void)sparse_index_workspace_capacity_bytes(t, c);
    Operands args(output, DType::BF16, {D, heads, t}, exec);
    args.input(q, DType::BF16, {D, heads, t}, "q");
    args.input(kv, DType::U8, {528, c}, "kv");
    args.input(ids, DType::I32, {top, t}, "ids");
    attend<<<heads * t, threads, 0, exec.stream()>>>(
        static_cast<const B*>(q.data), static_cast<const Row<4>*>(kv.data),
        static_cast<const int*>(ids.data), static_cast<B*>(output.data), c - t);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
