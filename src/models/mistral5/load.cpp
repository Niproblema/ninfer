#include "models/mistral5/load.h"
#include "models/registry.h"

namespace ninfer::models::mistral5 {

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
    if (resident_banks < 0 || std::size_t(resident_banks) > plan.ids.banks.size())
        throw std::invalid_argument("Mistral 5: resident bank count outside model");
    plan.devices.assign(b.weights.size(), device);
    for (const auto& [first, second] : plan.ids.banks) {
        const auto& bank = plan.banks.emplace_back(
            moe::describe_bank(reader, b.at(first).reference, b.at(second).reference));
        const bool resident       = plan.bank_devices.size() < std::size_t(resident_banks);
        const auto target         = resident ? device : Device::cpu();
        plan.devices[first.index] = plan.devices[second.index] = target;
        plan.bank_devices.push_back(target);
        plan.specs.push_back({bank.gate_up.layout, bank.down.layout, resident});
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < b.weights.size(); ++i) {
        const auto target = plan.devices[i];
        const auto access = target == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                    : artifact::HostAccess::CpuOnly;
        for (const auto& part : b.weights[i].reference.binding.parts)
            requests.push_back({part.object, target, access});
    }
    plan.parameters = std::move(b.weights);
    plan.storage    = artifact::plan_materialization(reader, requests, std::move(binder).finish());
    return plan;
}

TextShard load_text(TextLoadPlan&& plan, CudaExecutionView transfer) {
    if (!plan.storage.source || plan.storage.device != transfer.device())
        throw std::invalid_argument("Mistral 5: invalid text transfer device or source");
    const auto& reader = *plan.storage.source;
    auto backing       = artifact::materialize(reader, std::move(plan.storage), transfer);
    const auto bound   = resolve_weights(std::move(plan.parameters), backing, plan.devices);
    auto weights       = resolve_text(plan.ids, bound);
    auto banks         = moe::bind_banks(plan.banks, backing, plan.bank_devices);
    return {std::move(plan.config), std::move(plan.specs), std::move(backing), std::move(weights),
            std::move(banks)};
}
} // namespace ninfer::models::mistral5
