#include "models/mistral5/frontend.h"
#include "artifact/binder.h"
#include "runtime/contract/request.h"
#include <chrono>

namespace ninfer::models::mistral5 {
Frontend::Frontend(const artifact::Reader& reader, std::uint32_t max_context)
    : max_context_(max_context) {
    artifact::Binder binder(reader);
    const auto bytes = binder.resource_bytes(binder.resource("text", "tekken.json"));
    const std::string_view json(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    tokenizer_ = std::make_shared<text::Tokenizer>(text::Tokenizer::from_tekken(json));
    if (!tokenizer_->has_exact_token_domain(262144))
        throw artifact::ArtifactError("Mistral 5: Tekken and vocabulary dimensions differ");
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return tokenizer_->encode(text, {.parse_added_tokens = false});
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> ids, bool) const {
    const auto start = std::chrono::steady_clock::now();
    if (ids.size() > max_context_)
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           runtime::context_length_error_message(ids.size(), max_context_));
    if (ids.empty()) throw std::invalid_argument("Mistral 5: empty prompt");
    for (auto id : ids)
        if (!tokenizer_->is_valid_token(id))
            throw std::invalid_argument("Mistral 5: token outside checkpoint vocabulary");
    PreparedPrompt out{std::move(ids), {}};
    out.stats.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

PreparedPrompt Frontend::prepare(PromptInput, const PreparationControl&) const {
    throw std::invalid_argument(
        "Mistral 5 scoring accepts raw token IDs, chat formatting is unavailable");
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return prepare(std::move(input), control).summary().prompt_tokens;
}
} // namespace ninfer::models::mistral5
