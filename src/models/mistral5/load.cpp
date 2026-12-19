#include "models/mistral5/load.h"
#include "models/registry.h"

namespace ninfer::models::mistral5 {

namespace {
void place(TextLoadPlan& plan, const artifact::Reader& reader, Device device, int resident_banks,
           artifact::PreparedResources resources) {
    if (resident_banks < 0 || std::size_t(resident_banks) > plan.ids.banks.size())
        throw std::invalid_argument("Mistral 5: resident bank count outside model");
    plan.devices.assign(plan.parameters.size(), device);
    plan.bank_devices.clear();
    plan.specs.clear();
    for (std::size_t i = 0; i < plan.banks.size(); ++i) {
        const auto [first, second] = plan.ids.banks[i];
        const auto& bank           = plan.banks[i];
        const bool resident        = i < std::size_t(resident_banks);
        const auto target          = resident ? device : Device::cpu();
        plan.devices[first.index] = plan.devices[second.index] = target;
        plan.bank_devices.push_back(target);
        plan.specs.push_back({bank.gate_up.layout, bank.down.layout, resident});
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < plan.parameters.size(); ++i) {
        const auto target = plan.devices[i];
        const auto access = target == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                    : artifact::HostAccess::CpuOnly;
        for (const auto& part : plan.parameters[i].reference.binding.parts)
            requests.push_back({part.object, target, access});
    }
    plan.storage = artifact::plan_materialization(reader, requests, std::move(resources));
}

} // namespace

TextLoadPlan plan_text_load(const artifact::Reader& reader, Device device, int resident_banks) {
    if (device.type() != DeviceType::CUDA)
        throw std::invalid_argument("Mistral 5: text weights require a CUDA device");
    if (resolve_architecture(reader.directory()) != Architecture::MistralLarge5)
        throw artifact::ArtifactError("Mistral 5: wrong text architecture");
    TextLoadPlan plan;
    plan.config = parse_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    Bindings b(binder);
    plan.ids = bind_text(b, plan.config);
    for (const auto& [first, second] : plan.ids.banks)
        plan.banks.push_back(
            moe::describe_bank(reader, b.at(first).reference, b.at(second).reference));
    plan.parameters = std::move(b.weights);
    place(plan, reader, device, resident_banks, std::move(binder).finish());
    return plan;
}

void place_text_banks(TextLoadPlan& plan, int resident_banks) {
    if (!plan.storage.source) throw std::invalid_argument("Mistral 5: missing text reader");
    place(plan, *plan.storage.source, plan.storage.device, resident_banks,
          std::move(plan.storage.resources));
}

TextShard load_text(TextLoadPlan&& plan, CudaExecutionView transfer,
                    const StartupObserver* observer) {
    if (!plan.storage.source || plan.storage.device != transfer.device())
        throw std::invalid_argument("Mistral 5: invalid text transfer device or source");
    const auto& reader = *plan.storage.source;
    auto backing       = artifact::materialize(reader, std::move(plan.storage), transfer, observer);
    const auto bound   = resolve_weights(std::move(plan.parameters), backing, plan.devices);
    auto weights       = resolve_text(plan.ids, bound);
    auto banks         = moe::bind_banks(plan.banks, backing, plan.bank_devices);
    return {std::move(plan.config), std::move(plan.specs), std::move(backing), std::move(weights),
            std::move(banks)};
}
} // namespace ninfer::models::mistral5
