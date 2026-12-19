#pragma once
#include "models/mistral5/attention.h"
#include "core/weight_bank.h"
#include <optional>

namespace ninfer::models::mistral5 {

struct ConnectionIds {
    WeightId gain, read, write, retention;
};

struct ExpertIds {
    WeightId shortcut_read, shortcut_gain, gate, bias, down, up, norm;
    ExpertBankId bank;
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
    std::vector<std::pair<WeightId, WeightId>> banks;
    WeightId embedding;
    std::vector<BlockIds> blocks;
    WeightId readout, norm, output;
};

[[nodiscard]] TextIds bind_text(Bindings&, const Config&);
} // namespace ninfer::models::mistral5
