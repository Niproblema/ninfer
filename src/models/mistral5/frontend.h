#pragma once
#include "artifact/reader.h"
#include "ninfer/types.h"
#include "text/tokenizer.h"

namespace ninfer::models::mistral5 {
struct PreparedPrompt {
    std::vector<TokenId> tokens;
    PromptPreparationStats stats;

    PromptSummary summary() const noexcept {
        return {.prompt_tokens = std::uint32_t(tokens.size())};
    }

    PromptPreparationStats preparation_stats() const noexcept { return stats; }
};

class Frontend {
public:
    explicit Frontend(const artifact::Reader&, std::uint32_t max_context);
    std::vector<TokenId> tokenize_text(std::string_view) const;
    PreparedPrompt prepare_tokens(std::vector<TokenId>, bool allow_prefix_identity) const;
    PreparedPrompt prepare(PromptInput, const PreparationControl&) const;
    std::uint32_t count_tokens(PromptInput, const PreparationControl&) const;

    ModelSamplingDefaults sampling_defaults() const noexcept { return {}; }

    SamplingPreset sampling_for(const PreparedPrompt&) const noexcept { return {}; }

    MediaCacheSummary media_cache_summary() const { return {}; }

    std::shared_ptr<const void> identity() const noexcept { return tokenizer_; }
private:
    std::shared_ptr<const text::Tokenizer> tokenizer_;
    std::uint32_t max_context_;
};
} // namespace ninfer::models::mistral5
