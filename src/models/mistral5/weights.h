#pragma once
#include "models/mistral5/attention.h"
#include <optional>

namespace ninfer::models::mistral5 {

struct ConnectionIds {
    WeightId gain, read, write, retention;
};

struct ExpertIds {
    WeightId shortcut_read, shortcut_gain, gate, bias, down, up, norm, w1, w2;
};

struct FeedForwardIds {
    ConnectionIds connection;
    WeightId w1, w2;
    std::optional<ExpertIds> experts;
};

struct BlockIds {
    ConnectionIds connection;
    AttentionIds attention;
    std::optional<FeedForwardIds> ffn;
};

struct TextIds {
    WeightId embedding;
    std::vector<BlockIds> blocks;
    WeightId readout, norm, output;
};

[[nodiscard]] TextIds bind_text(Bindings&, const Config&);
} // namespace ninfer::models::mistral5
