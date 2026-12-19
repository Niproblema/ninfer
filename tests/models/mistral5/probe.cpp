#include "models/mistral5/experts.h"
#include "models/mistral5/text.h"
#include "models/mistral5/load.h"
#include <charconv>
#include "ninfer/ops/linear_scores.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/target_logprobs.h"
#include "core/buffer.h"
#include "core/transfer.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <fstream>
#include <optional>
#include <sstream>
#include <thread>

using namespace ninfer;
using namespace ninfer::models::mistral5;

// Optional validation of a converted artifact with real weights, outside the Engine.
// Usage: probe ARTIFACT RESIDENT_BANKS CHUNK GENERATE [--stepwise] [--check-head] [--fixed FILE]
// Optional FILE lists pairs of zero-based host bank and expert IDs to retain.
// Each stdin line holds one token sequence. Prints the teacher-forced mean NLL of the
// line and its greedy continuation from the device FP32 head. --stepwise adds the hidden
// difference between chunked prefill and token-by-token execution of the same sequence.
// --check-head compares every device score column with an independent Host readout.
namespace {
constexpr int H = 3072, V = 262144;
using Clock = std::chrono::steady_clock;

int integer(std::string_view word) {
    int value;
    const auto end          = word.data() + word.size();
    const auto [pos, error] = std::from_chars(word.data(), end, value);
    if (error != std::errc{} || pos != end || value < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return value;
}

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

    explicit Readout(const std::vector<std::uint16_t>& words) : table(words.size()) {
        parallel([&](int begin, int end) {
            for (std::size_t i = std::size_t(begin) * H; i < std::size_t(end) * H; ++i)
                table[i] = bf16(words[i]);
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

// Largest disagreement between the device head and the Host readout.
struct HeadCheck {
    double score = 0, nll = 0;
    int columns = 0, argmax = 0;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc < 5) return 77;
    const int resident_banks = integer(argv[2]), chunk = integer(argv[3]),
              generate = integer(argv[4]);
    std::vector<ExpertKey> fixed;
    bool stepwise = false, check_head = false;
    for (int i = 5; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--fixed" && i + 1 < argc) {
            std::ifstream input(argv[++i]);
            if (!input) throw std::invalid_argument("cannot open fixed expert file");
            for (std::string bank, expert; input >> bank;) {
                if (!(input >> expert)) throw std::invalid_argument("missing expert ID");
                fixed.push_back({{unsigned(integer(bank))}, unsigned(integer(expert))});
            }
            if (input.bad()) throw std::runtime_error("cannot read fixed expert file");
        } else if (flag == "--stepwise")
            stepwise = true;
        else if (flag == "--check-head")
            check_head = true;
        else
            return 77;
    }
    auto start = Clock::now();
    artifact::Reader reader(argv[1]);
    DeviceContext ctx;
    const auto exec = ctx.execution_view();
    auto placement  = plan_text_load(reader, ctx.device(), resident_banks);
    const int limit = placement.config.max_context;
    if (!chunk || chunk > limit || generate >= limit)
        throw std::invalid_argument("invalid chunk or generation length");
    std::optional<TextShard> shard;
    std::optional<Readout> readout;
    HeadCheck check;

    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<int> tokens;
        std::istringstream in(line);
        for (std::string word; in >> word;) {
            const int id = integer(word);
            if (id >= V) throw std::invalid_argument("token outside the vocabulary");
            if (tokens.size() >= std::size_t(limit - generate))
                throw std::invalid_argument("prompt and generation exceed context");
            tokens.push_back(id);
        }
        if (tokens.empty()) continue;
        if (!shard) {
            shard.emplace(load_text(std::move(placement), ctx.transfer_view()));
            const auto& stats = shard->backing.stats();
            std::cerr << "loaded in " << seconds(start) << " s, device "
                      << stats.device_capacity_bytes / 1.e9 << " GB, host "
                      << stats.host_capacity_bytes / 1.e9 << " GB\n";
            if (check_head) {
                std::vector<std::uint16_t> words(std::size_t(V) * H);
                copy_bytes({words.data(), words.size() * 2, Device::cpu()},
                           {shard->weights.output.qdata, words.size() * 2, ctx.device()}, exec);
                readout.emplace(words);
            }
        }
        const auto& config  = shard->config;
        const auto& weights = shard->weights;
        const int prompt = int(tokens.size()), capacity = prompt + generate;
        const auto plan = plan_experts(shard->specs, std::min(chunk, prompt), fixed);
        std::cerr << "fixed " << plan.cache.config.fixed_bytes << " pool "
                  << plan.cache.config.capacity_bytes << " bytes\n";
        ExpertSchedule schedule(shard->sources, plan, ctx);
        const auto layout = plan_state(config, capacity);
        DeviceBuffer state(ctx.device(), layout.bytes);
        DeviceBuffer scratch(ctx.device(),
                             text_workspace_bytes(config, std::min(chunk, prompt), capacity));
        MemoryArena arena(scratch.span());
        const int width = std::min(chunk, prompt);
        DeviceBuffer scores(ctx.device(), std::size_t(V) * width * sizeof(float)),
            keys(ctx.device(), width * sizeof(std::int64_t)),
            targets(ctx.device(), width * sizeof(int)),
            logprobs(ctx.device(), width * sizeof(float)),
            head_scratch(ctx.device(), std::max<std::size_t>(
                                           256, ops::vocabulary_candidates_workspace_capacity_bytes(
                                                    V, width, 1)));
        MemoryArena head_arena(head_scratch.span());
        DeviceBuffer in_ids(ctx.device(), width * sizeof(int)),
            out(ctx.device(), std::size_t(H) * width * 2);
        std::vector<std::uint16_t> words;
        std::vector<float> hidden, nlls;
        std::vector<int> best;
        double model_seconds = 0;
        // Hidden columns, then the production head: FP32 scores, greedy candidates and the
        // log-probability of each next token. The last column has no target and scores token 0.
        auto run = [&](int prefix, int t) {
            in_ids.copy_from_host(tokens.data() + prefix, t * sizeof(int));
            std::vector<int> wanted(t, 0);
            for (int i = 0; i < t && prefix + i + 1 < int(tokens.size()); ++i)
                wanted[i] = tokens[prefix + i + 1];
            targets.copy_from_host(wanted.data(), t * sizeof(int));
            Tensor id_tensor(in_ids.span(), DType::I32, {t});
            Tensor out_tensor(out.span(), DType::BF16, {H, t});
            Tensor score_tensor(scores.span(), DType::FP32, {V, t});
            Tensor key_tensor(keys.span(), DType::I64, {1, t, 1});
            Tensor target_tensor(targets.span(), DType::I32, {t});
            Tensor logprob_tensor(logprobs.span(), DType::FP32, {t});
            const auto s = Clock::now();
            try {
                text_hidden(config, weights, schedule, layout, state.span(), prefix, id_tensor,
                            out_tensor, arena, exec);
                ops::linear_scores(out_tensor, weights.output, score_tensor, exec);
                ops::vocabulary_candidates(score_tensor.view({V, t, 1}), 0, V, nullptr, {}, {},
                                           ops::CandidateFormat::Keys, key_tensor, head_arena,
                                           exec);
                ops::target_logprobs(score_tensor, target_tensor, V, logprob_tensor, exec);
                ctx.synchronize();
            } catch (...) {
                try {
                    ctx.synchronize();
                } catch (...) {}
                throw;
            }
            model_seconds += seconds(s);
            words.resize(std::size_t(H) * t);
            out.copy_to_host(words.data(), words.size() * sizeof(std::uint16_t));
            hidden.resize(words.size());
            for (std::size_t i = 0; i < words.size(); ++i) hidden[i] = bf16(words[i]);
            std::vector<std::uint64_t> key(t);
            std::vector<float> logprob(t);
            keys.copy_to_host(key.data(), t * sizeof(std::uint64_t));
            logprobs.copy_to_host(logprob.data(), t * sizeof(float));
            best.resize(t);
            nlls.resize(t);
            for (int i = 0; i < t; ++i) {
                best[i] = int(UINT32_MAX - std::uint32_t(key[i]));
                nlls[i] = -logprob[i];
                if (best[i] < 0 || best[i] >= V || !std::isfinite(nlls[i]))
                    throw std::runtime_error("invalid candidate or target log probability");
            }
            if (!readout) return;
            std::vector<float> device_scores(std::size_t(V) * t);
            scores.copy_to_host(device_scores.data(), device_scores.size() * sizeof(float));
            for (int i = 0; i < t; ++i) {
                const auto host  = readout->logits(hidden.data() + std::size_t(i) * H);
                const auto* mine = device_scores.data() + std::size_t(i) * V;
                for (int v = 0; v < V; ++v) {
                    if (!std::isfinite(host[v]) || !std::isfinite(mine[v]))
                        throw std::runtime_error("non-finite host or device logit");
                    check.score = std::max(check.score, std::abs(double(host[v]) - mine[v]));
                }
                const auto r = score(host, wanted[i]);
                check.nll    = std::max(check.nll, std::abs(r.nll - nlls[i]));
                check.argmax += r.best != best[i];
                ++check.columns;
            }
        };

        state.fill();
        std::vector<float> reference;
        double nll = 0;
        int next = -1, correct = 0;
        for (int prefix = 0; prefix < prompt; prefix += chunk) {
            const int t = std::min(chunk, prompt - prefix);
            run(prefix, t);
            reference.insert(reference.end(), hidden.begin(), hidden.end());
            for (int i = 0; i < t; ++i) {
                const int position = prefix + i;
                if (position + 1 < prompt) {
                    nll += nlls[i];
                    correct += best[i] == tokens[position + 1];
                }
                next = best[i];
            }
        }
        std::cout << "tokens " << prompt << " prefill " << model_seconds << " s";
        if (prompt > 1)
            std::cout << " nll " << nll / (prompt - 1) << " ppl " << std::exp(nll / (prompt - 1))
                      << " top1 " << double(correct) / (prompt - 1);
        std::cout << " uploaded " << schedule.uploaded_bytes() / 1.e9 << " GB\n";

        if (generate) {
            std::cout << "generated";
            model_seconds       = 0;
            const auto uploaded = schedule.uploaded_bytes();
            for (int i = 0; i < generate; ++i) {
                tokens.push_back(next);
                std::cout << ' ' << next << std::flush;
                run(prompt + i, 1);
                next = best[0];
            }
            std::cout << "\ndecode " << model_seconds / generate * 1.e3 << " ms/token, uploaded "
                      << (schedule.uploaded_bytes() - uploaded) / 1.e6 / generate << " MB/token\n";
        }
        if (stepwise) {
            tokens.resize(prompt);
            const auto uploaded = schedule.uploaded_bytes();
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
                if (i + 1 < prompt) step_nll += nlls[0];
            }
            std::cout << "stepwise relative RMS difference " << std::sqrt(error / power)
                      << " worst token " << worst;
            if (prompt > 1) std::cout << " nll " << step_nll / (prompt - 1);
            std::cout << " uploaded " << (schedule.uploaded_bytes() - uploaded) / 1.e6 / prompt
                      << " MB/token";
            std::cout << "\n";
        }
    }
    if (check.columns)
        std::cout << "head check over " << check.columns << " columns: largest score difference "
                  << check.score << ", largest NLL difference " << check.nll
                  << ", argmax mismatches " << check.argmax << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "probe: " << e.what() << "\n";
    return 1;
}
