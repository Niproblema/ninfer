#pragma once
#include "models/mistral5/attention.h"
#include "ops/op_tester.h"
#include <array>

namespace ninfer::test::nano {
using namespace models::mistral5;
constexpr int H = 3072;

// All projections pick a single channel, giving a tractable analytic reference
// through the full native projections, convolution, recurrent update and readout.
struct Fixture {
    std::vector<DeviceBuffer> buffers;

    Weight matrix(int n, int k, bool mx, int source, int stride = 1) {
        const auto g = weight_geometry(mx ? QType::MXFP8 : QType::BF16,
                                       mx ? QuantLayout::RowGroupScale : QuantLayout::Contiguous,
                                       std::array<std::uint64_t, 2>{unsigned(n), unsigned(k)});
        std::vector<unsigned char> data(g.bytes);
        if (mx) std::fill(data.begin() + g.scale_offset, data.end(), 127);
        if (source >= 0)
            for (int r = 0; r < n; r += stride) {
                const int index = r * k + source;
                if (mx)
                    data[index] = 0x38;
                else {
                    const auto one = f32_to_bf16(1.F);
                    std::memcpy(data.data() + 2 * index, &one, 2);
                }
            }
        auto& buf = buffers.emplace_back(to_device(data));
        WeightParent parent{g, buf.device(), static_cast<const std::byte*>(buf.data())};
        return native_weight({g.shape, {{&parent, 0, g.elements}}});
    }

    Tensor constant(int n, float value) {
        auto& buf = buffers.emplace_back(to_device_bf16(std::vector<float>(n, value)));
        return Tensor(buf.span(), DType::BF16, {n});
    }

    Tensor taps(int n) {
        std::vector<float> data(4 * n);
        std::fill_n(data.begin() + 2 * n, n, .5F);
        std::fill_n(data.begin() + 3 * n, n, 1.F);
        auto& buf = buffers.emplace_back(to_device_bf16(data));
        return Tensor(buf.span(), DType::BF16, {n, 4});
    }

    AttentionWeights delta() {
        return DeltaWeights<Weight, Tensor>{matrix(3072, H, false, 0),
                                            matrix(9216, H, false, 0),
                                            matrix(4608, H, false, 1),
                                            matrix(72, H, false, -1),
                                            matrix(24, H, false, -1),
                                            matrix(1536, H, false, 0),
                                            matrix(H, 1536, false, 1535),
                                            taps(3072),
                                            taps(9216),
                                            taps(4608),
                                            constant(24, 0),
                                            constant(24, 0),
                                            constant(1536, 1)};
    }

    AttentionWeights sparse() {
        return SparseWeights<Weight, Tensor>{matrix(4096, H, true, 0),
                                             matrix(256, H, true, 1),
                                             matrix(256, H, true, 1),
                                             matrix(H, 4096, true, 4095),
                                             matrix(512, H, true, 0, 128),
                                             matrix(128, H, false, 2, 128),
                                             matrix(4, H, false, 0),
                                             constant(H, 1),
                                             constant(H, 0),
                                             constant(128, 1),
                                             constant(128, 0)};
    }
};

} // namespace ninfer::test::nano
