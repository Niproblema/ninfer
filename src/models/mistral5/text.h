#pragma once

#include "models/mistral5/weights.h"
#include "ninfer/ops/moe.h"

namespace ninfer::models::mistral5 {

struct Connection {
    Tensor gain, read, write, retention;
};

struct ExpertWeights {
    Tensor shortcut_read, shortcut_gain;
    Weight gate;
    Tensor bias;
    Weight down, up;
    Tensor norm;
    ExpertBankId bank;
};

struct FeedForwardWeights {
    Connection connection;
    Weight w1, w2;
    std::optional<ExpertWeights> experts;
};

struct BlockWeights {
    Connection connection;
    AttentionWeights attention;
    std::optional<FeedForwardWeights> ffn;
};

struct TextWeights {
    Weight embedding;
    std::vector<BlockWeights> blocks;
    Tensor readout, norm;
    Weight output;
};

// Expert banks are numbered in traversal order. All views borrow the shard.
[[nodiscard]] TextWeights resolve_text(const TextIds&, std::span<const BoundWeight>);

class ExpertSchedule;
[[nodiscard]] std::size_t text_workspace_bytes(const Config&, int tokens, int context);

// One contiguous suffix of a single request. IDs are I32 [T], output is the final
// normalized BF16 [3072,T] before unembedding. Caller owns the committed prefix,
// resets recurrent state for a new sequence, and restores state after a failed step.
void text_hidden(const Config&, const TextWeights&, ExpertSchedule&, const StateLayout&,
                 MemorySpan state, int prefix, const Tensor& ids, Tensor& hidden, MemoryArena&,
                 CudaExecutionView);
} // namespace ninfer::models::mistral5
