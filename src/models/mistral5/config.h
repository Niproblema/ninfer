#pragma once

#include "artifact/schema.h"
#include <vector>

namespace ninfer::models::mistral5 {

enum class Mixer { DeltaProduct, Sparse };
enum class FeedForward { None, Dense, Experts };

struct Block {
    int index;
    Mixer mixer;
    FeedForward ffn;

    // Dense FFNs own a separate checkpoint prefix. Experts use the mixer prefix.
    int ffn_index() const { return index + int(ffn == FeedForward::Dense); }
};

struct Config {
    std::vector<Block> blocks;
    int max_context;
    float epsilon, index_epsilon, max_forget, clamp, route_scale;
};

[[nodiscard]] Config parse_config(const artifact::Json& text);
} // namespace ninfer::models::mistral5
