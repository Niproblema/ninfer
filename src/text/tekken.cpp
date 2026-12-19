#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace ninfer::text {
namespace {
constexpr std::string_view pattern =
    R"tekken([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tekken";

std::string token_bytes(std::string_view s) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (s.empty() || s.size() % 4) throw std::invalid_argument("Tekken: invalid base64 length");
    const unsigned padding = s.ends_with("==") ? 2 : s.ends_with("=") ? 1 : 0;
    s.remove_suffix(padding);
    unsigned bits = 0, count = 0;
    std::string out;
    for (char c : s) {
        const auto digit = alphabet.find(c);
        if (digit == alphabet.npos) throw std::invalid_argument("Tekken: invalid base64 digit");
        bits = (bits << 6) | unsigned(digit);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out.push_back(static_cast<char>(bits >> count));
        }
    }
    if (bits & ((1u << count) - 1)) throw std::invalid_argument("Tekken: invalid base64 padding");
    return out;
}
} // namespace

Tokenizer Tokenizer::from_tekken(std::string_view json) try {
    using Json           = nlohmann::json;
    const auto root      = Json::parse(json);
    const auto& config   = root.at("config");
    const auto& special  = root.at("special_tokens");
    const auto& ordinary = root.at("vocab");
    const auto size      = special.size() + ordinary.size();
    if (config.at("version") != "v15" || config.at("pattern") != pattern || !special.is_array() ||
        !ordinary.is_array() || ordinary.size() < 256 ||
        config.at("default_num_special_tokens") != special.size() ||
        config.at("default_vocab_size") != size || config.at("num_vocab_tokens") != size ||
        size > 1000000)
        throw std::invalid_argument("Tekken: unsupported pretokenizer or token domain");

    Tokenizer t;
    t.pipeline_ = {false, BpeSplit::TekkenV15, true};
    t.decoded_token_bytes_.reserve(size);
    t.valid_token_ids_.assign(size, true);
    t.special_token_ids_.resize(size);
    std::unordered_set<std::string> seen;
    for (const auto& item : special) {
        const auto id     = t.added_tokens_.size();
        const auto& bytes = item.at("token_str").get_ref<const std::string&>();
        if (item.at("rank") != id || bytes.empty() || !seen.insert(bytes).second)
            throw std::invalid_argument("Tekken: invalid special token");
        const auto control = item.at("is_control").get<bool>();
        t.decoded_token_bytes_.push_back(bytes);
        t.special_token_ids_[id] = control;
        t.added_tokens_.push_back({.id = int(id), .content = bytes, .special = control});
        t.added_token_candidates_[static_cast<unsigned char>(bytes.front())].push_back(id);
    }
    for (auto& candidates : t.added_token_candidates_)
        std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
            return t.added_tokens_[a].content.size() > t.added_tokens_[b].content.size();
        });

    // Rank is the merge priority of the entire byte string, including partial UTF-8.
    t.whole_token_ids_.reserve(ordinary.size());
    for (const auto& item : ordinary) {
        const auto rank = t.whole_token_ids_.size();
        const int id    = int(special.size() + rank);
        auto bytes      = token_bytes(item.at("token_bytes").get_ref<const std::string&>());
        if (item.at("rank") != rank || !t.whole_token_ids_.emplace(bytes, id).second)
            throw std::invalid_argument("Tekken: invalid byte token rank or duplicate bytes");
        if (rank < 256) {
            if (bytes.size() != 1 || static_cast<unsigned char>(bytes.front()) != rank)
                throw std::invalid_argument("Tekken: invalid byte alphabet");
            t.byte_token_ids_[rank] = id;
        }
        t.decoded_token_bytes_.push_back(std::move(bytes));
    }
    return t;
} catch (const nlohmann::json::exception& e) {
    throw std::invalid_argument(std::string("invalid tekken.json: ") + e.what());
}
} // namespace ninfer::text
