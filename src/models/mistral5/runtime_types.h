#pragma once
#include "models/mistral5/session.h"

namespace ninfer::models::mistral5 {
struct RuntimeTypes {
    using ModelDefinition = Config;
    using ModelShard      = TextShard;
    using Parameters      = mistral5::Parameters;
    using Profile         = ScoreLayout;
    using Frontend        = mistral5::Frontend;
    using PreparedPrompt  = mistral5::PreparedPrompt;
    using ExecutionTypes  = mistral5::ExecutionTypes;
    using RankProgram     = mistral5::RankProgram;
    using Session         = mistral5::Session;
    using PreparedSession = mistral5::PreparedSession;
    using ScoreComplete   = mistral5::ScoreComplete;
};
} // namespace ninfer::models::mistral5
