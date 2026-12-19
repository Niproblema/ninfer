#include "models/mistral5/attention.h"
#include "models/mistral5/workspace.h"
#include "ninfer/ops/sparse_mqa.h"

namespace ninfer::models::mistral5 {
std::size_t attention_workspace_bytes(Mixer mixer, int tokens, int context) {
    if (tokens < 1 || tokens > context)
        throw std::invalid_argument("Mistral 5: invalid attention extent");
    WorkspaceLayoutBuilder a;
    if (mixer == Mixer::DeltaProduct) {
        (void)DeltaBuffers(a, tokens);
    } else {
        const auto bytes = ops::sparse_index_workspace_capacity_bytes(tokens, context);
        (void)SparseBuffers(a, tokens);
        if (bytes) (void)a.alloc_bytes(bytes);
    }
    return a.peak_bytes();
}
} // namespace ninfer::models::mistral5
