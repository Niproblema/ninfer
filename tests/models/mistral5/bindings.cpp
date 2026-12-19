#include "models/mistral5/weights.h"
#include "models/common/bindings.h"
#include <iostream>

using namespace ninfer;
using namespace ninfer::models::mistral5;

// Optional cold validation of a converted artifact, without allocating weight storage.
int main(int argc, char** argv) {
    if (argc != 2) return 77;
    artifact::Reader reader(argv[1]);
    const auto& d     = reader.directory();
    const auto config = parse_config(d.component("text").config);
    artifact::Binder binder(reader);
    models::Bindings b(binder);
    const auto text  = bind_text(b, config);
    std::size_t uses = 0;
    for (const auto& p : b.weights) uses += p.uses.size();
    if (uses != d.uses.size() || b.weights.size() != d.bindings.size() ||
        reader.payload_read_bytes() != 0)
        throw std::runtime_error(
            "Mistral 5: incomplete binding coverage or unexpected payload read");
    std::cout << text.blocks.size() << " blocks, " << b.weights.size() << " parameters, " << uses
              << " uses\n";
    return 0;
}
