#include "models/mistral5/experts.h"
#include "models/mistral5/text.h"
#include "models/common/bindings.h"
#include "core/buffer.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

using namespace ninfer;
using namespace ninfer::models::mistral5;

// Optional validation of a converted artifact with real weights, outside the Engine.
// Usage: probe ARTIFACT RESIDENT_BANKS CHUNK GENERATE [--stepwise]
// Each stdin line holds one token sequence. Prints the teacher-forced mean NLL of the
// line, its greedy continuation, and (--stepwise) the largest hidden difference between
// chunked prefill and token-by-token execution of the same sequence.
namespace {
constexpr int H = 3072, V = 262144;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

float bf16(std::uint16_t word) {
    const std::uint32_t bits = std::uint32_t(word) << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

// FP32 logits of BF16 hidden columns against the BF16 output table, on the Host.
struct Readout {
    std::vector<float> table;

    explicit Readout(const std::byte* words) : table(std::size_t(V) * H) {
        parallel([&](int begin, int end) {
            for (std::size_t i = std::size_t(begin) * H; i < std::size_t(end) * H; ++i) {
                std::uint16_t word;
                std::memcpy(&word, words + 2 * i, 2);
                table[i] = bf16(word);
            }
        });
    }

    template <class F>
    static void parallel(F&& body) {
        const int workers = int(std::max(1U, std::thread::hardware_concurrency()));
        std::vector<std::thread> threads;
        for (int w = 0; w < workers; ++w)
            threads.emplace_back([&, w] {
                body(int(std::int64_t(V) * w / workers), int(std::int64_t(V) * (w + 1) / workers));
            });
        for (auto& t : threads) t.join();
    }

    std::vector<float> logits(const float* hidden) const {
        std::vector<float> out(V);
        parallel([&](int begin, int end) {
            for (int v = begin; v < end; ++v) {
                const float* row = table.data() + std::size_t(v) * H;
                float acc[16]    = {};
                for (int k = 0; k < H; k += 16)
                    for (int j = 0; j < 16; ++j) acc[j] += row[k + j] * hidden[k + j];
                float sum = 0;
                for (float a : acc) sum += a;
                out[v] = sum;
            }
        });
        return out;
    }
};

struct Result {
    int best;
    double nll;
};

Result score(const std::vector<float>& logits, int target) {
    int best = 0;
    for (int v = 1; v < V; ++v)
        if (logits[v] > logits[best]) best = v;
    double sum = 0;
    for (float l : logits) sum += std::exp(double(l) - logits[best]);
    return {best, target < 0 ? 0 : std::log(sum) - (double(logits[target]) - logits[best])};
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 5) return 77;
    const int resident_banks = std::stoi(argv[2]), chunk = std::stoi(argv[3]),
              generate  = std::stoi(argv[4]);
    const bool stepwise = argc > 5 && std::string_view(argv[5]) == "--stepwise";
    auto start          = Clock::now();
    artifact::Reader reader(argv[1]);
    const auto config = parse_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    models::Bindings b(binder);
    const auto ids = bind_text(b, config);

    DeviceContext ctx;
    const auto exec = ctx.execution_view();
    std::vector<Device> devices(b.weights.size(), ctx.device());
    std::vector<artifact::HostAccess> access(b.weights.size(), artifact::HostAccess::CpuOnly);
    devices[ids.output.index] = Device::cpu();
    int banks                 = 0;
    for (const auto& block : ids.blocks)
        if (block.ffn && block.ffn->experts && banks++ >= resident_banks)
            for (auto id : {block.ffn->experts->w1, block.ffn->experts->w2}) {
                devices[id.index] = Device::cpu();
                access[id.index]  = artifact::HostAccess::CudaTransfer;
            }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < b.weights.size(); ++i)
        for (const auto& part : b.weights[i].reference.binding.parts)
            requests.push_back({part.object, devices[i], access[i]});
    std::vector<std::array<artifact::ObjectHandle, 2>> objects;
    for (const auto& block : ids.blocks)
        if (block.ffn && block.ffn->experts)
            objects.push_back(
                {b.at(block.ffn->experts->w1).reference.binding.parts.front().object,
                 b.at(block.ffn->experts->w2).reference.binding.parts.front().object});
    const auto backing = artifact::materialize(
        reader, artifact::plan_materialization(reader, requests, std::move(binder).finish()),
        ctx.transfer_view());
    const auto bound   = models::resolve_weights(std::move(b.weights), backing, devices);
    const auto weights = resolve_text(ids, bound);
    std::cerr << "loaded in " << seconds(start) << " s, device "
              << backing.stats().device_capacity_bytes / 1.e9 << " GB, host "
              << backing.stats().host_capacity_bytes / 1.e9 << " GB\n";

    std::vector<ExpertBankSource> sources;
    std::vector<ExpertBankCacheSpec> specs;
    banks = 0;
    for (const auto& block : ids.blocks) {
        if (!block.ffn || !block.ffn->experts) continue;
        const bool resident = banks < resident_banks;
        auto bank           = [&](models::WeightId id) {
            const auto* parent = bound[id.index].view.parts.front().parent;
            const auto& g      = parent->geometry;
            return bind_weight_bank(*parent,
                                    describe_weight_bank(g, {0, 512, g.shape[1], g.shape[1]}));
        };
        ExpertBankSource source{bank(block.ffn->experts->w1), bank(block.ffn->experts->w2)};
        if (!resident) {
            source.gate_up_upload = backing.host_transfer_view(objects[banks][0]);
            source.down_upload    = backing.host_transfer_view(objects[banks][1]);
        }
        specs.push_back({source.gate_up.layout, source.down.layout, resident});
        sources.push_back(source);
        ++banks;
    }
    const Readout readout(bound[ids.output.index].view.parts.front().parent->data);

    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<int> tokens;
        std::istringstream in(line);
        for (int id; in >> id;) tokens.push_back(id);
        if (tokens.empty()) continue;
        const int prompt = int(tokens.size()), capacity = prompt + generate;
        const auto plan = plan_experts(specs, std::max(1, std::min(chunk, prompt)));
        ExpertSchedule schedule(sources, plan, ctx);
        const auto layout = plan_state(config, capacity);
        DeviceBuffer state(ctx.device(), layout.bytes);
        DeviceBuffer scratch(ctx.device(),
                             text_workspace_bytes(config, std::min(chunk, prompt), capacity));
        MemoryArena arena(scratch.span());
        std::vector<std::uint16_t> words;
        std::vector<float> hidden;
        auto run = [&](int prefix, int t) {
            DeviceBuffer in_ids(ctx.device(), t * sizeof(int)),
                out(ctx.device(), std::size_t(H) * t * 2);
            in_ids.copy_from_host(tokens.data() + prefix, in_ids.size());
            Tensor id_tensor(in_ids.span(), DType::I32, {t});
            Tensor out_tensor(out.span(), DType::BF16, {H, t});
            text_hidden(config, weights, schedule, layout, state.span(), prefix, id_tensor,
                        out_tensor, arena, exec);
            ctx.synchronize();
            words.resize(std::size_t(H) * t);
            out.copy_to_host(words.data(), out.size());
            hidden.resize(words.size());
            for (std::size_t i = 0; i < words.size(); ++i) hidden[i] = bf16(words[i]);
        };

        state.fill();
        std::vector<float> reference;
        double nll = 0;
        int next = -1, correct = 0;
        start                = Clock::now();
        double model_seconds = 0;
        for (int prefix = 0; prefix < prompt; prefix += chunk) {
            const int t  = std::min(chunk, prompt - prefix);
            const auto s = Clock::now();
            run(prefix, t);
            model_seconds += seconds(s);
            reference.insert(reference.end(), hidden.begin(), hidden.end());
            for (int i = 0; i < t; ++i) {
                const int position = prefix + i;
                if (position + 1 < prompt || generate) {
                    const auto r = score(readout.logits(hidden.data() + std::size_t(i) * H),
                                         position + 1 < prompt ? tokens[position + 1] : -1);
                    nll += r.nll;
                    correct += position + 1 < prompt && r.best == tokens[position + 1];
                    next = r.best;
                }
            }
        }
        std::cout << "tokens " << prompt << " prefill " << model_seconds << " s";
        if (prompt > 1)
            std::cout << " nll " << nll / (prompt - 1) << " ppl " << std::exp(nll / (prompt - 1))
                      << " top1 " << double(correct) / (prompt - 1);
        std::cout << " uploaded " << schedule.uploaded_bytes() / 1.e9 << " GB\n";

        if (generate) {
            std::cout << "generated";
            double decode_seconds = 0;
            const auto uploaded   = schedule.uploaded_bytes();
            for (int i = 0; i < generate; ++i) {
                tokens.push_back(next);
                std::cout << ' ' << next << std::flush;
                const auto s = Clock::now();
                run(prompt + i, 1);
                decode_seconds += seconds(s);
                next = score(readout.logits(hidden.data()), -1).best;
            }
            std::cout << "\ndecode " << decode_seconds / generate * 1.e3 << " ms/token, uploaded "
                      << (schedule.uploaded_bytes() - uploaded) / 1.e6 / generate << " MB/token\n";
        }
        if (stepwise) {
            state.fill();
            double error = 0, power = 0, worst = 0, step_nll = 0;
            for (int i = 0; i < prompt; ++i) {
                run(i, 1);
                double e = 0, p = 0;
                for (int k = 0; k < H; ++k) {
                    const double want = reference[std::size_t(i) * H + k];
                    e += (hidden[k] - want) * (hidden[k] - want);
                    p += want * want;
                }
                error += e;
                power += p;
                worst = std::max(worst, std::sqrt(e / p));
                if (i + 1 < prompt)
                    step_nll += score(readout.logits(hidden.data()), tokens[i + 1]).nll;
            }
            std::cout << "stepwise relative RMS difference " << std::sqrt(error / power)
                      << " worst token " << worst;
            if (prompt > 1) std::cout << " nll " << step_nll / (prompt - 1);
            std::cout << "\n";
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "probe: " << e.what() << "\n";
    return 1;
}
