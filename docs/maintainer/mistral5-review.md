# Mistral Large 5 text inference review

This is a development record for reviewers of `feat/mistral-5-nano` from
`5e78d161` on [Niproblema/ninfer](https://github.com/Niproblema/ninfer).
The target is text generation and scoring through the public C++ Engine.
The real-weight probe is a test executable. Public generation is still pending.

## Review map

| Change | Decision and review focus |
| --- | --- |
| `1707b6d1` | Tekken V15 uses byte ranks and groups digits from the right. Prior checks matched 510 real-vocabulary comparisons. Chat formatting and tool semantics remain separate. |
| `987224b2` | The routed branch reads the pre-mixer shortcut. The shared FFN reads the updated streams. A single stream consumes the MXFP4 banks. Host routes are read back before copying distinct experts. Check the order in `mistral5/text.cpp` and the scalar fixture in `tests/models/mistral5/text.cpp`. |
| `6c7b1c1c`, `2ac94ec5` | Require the supported indexer position setting and FP32 logits. Reject incompatible configurations during parsing. |
| `0e63ff10`, `f44458e9` | Allow A8 for MXFP8 uses only when dynamic block E4M3 is declared. Python tuple equality accepted JSON integer 1 as true. Require an actual boolean and test malformed declarations. Keep A16 execution pending a controlled quality comparison. |
| `c5767ee5`, `2ac94ec5` | BF16 vocabulary weights and BF16 inputs produce FP32 scores. Selection and target log probabilities consume those scores directly. The optional CPU probe readout accumulates in FP32. Independent op tests use higher precision. Speculative paths remain outside this milestone. |
| Architecture discovery | The converter now emits the pair `MistralLarge5ForCausalLM` and `mistral_large5_text`. Previously `model_type` was missing. Use one architecture entry independent of the checkpoint. Reconvert older artifacts. Engine startup now admits single-device causal scoring on the RTX 5090 build. Generation remains pending. |

Keep ownership with the model for placement, the cache for upload and reader
lifetimes, and the rank program for execution storage. Prefer extracting shared
session behavior for Nano when integrating the Engine. Leave the existing GLM
and Inkling sessions in place until their behavior can be tested with weights.
This is a proposed integration boundary. No session migration has occurred.

## Numerical investigation

The sandbox exposed a GeForce RTX 5090 with 32,607 MiB, driver 580.178.04,
CUDA compiler 13.0.88 and GCC 13.3. Native `delta/decode` stopped with
`cudaErrorCallRequiresNewerDriver` at `cudaStreamGetDevice`. A separate
`cudaMemcpyBatchAsync` probe hit the same error. Retest both on the new host.

Diagnostic runs used an external, single-device test adapter that checks stream
context ownership and expands batch copies into ordered asynchronous copies.
The virtual GPU also warned about a host-address fallback for mapped memory.
These runs exercise the kernels but cannot qualify native driver behavior,
host mapping, graph behavior on the destination, or performance. Queue waits
affect elapsed times. No driver workaround belongs in the product.

At `2ac94ec5` the adapter passed 13 linear score, 244 sampling and 38 reduction
cases with zero skips. The real artifact came from
`mistralai/NemoChonk-Nano-95B-A7B-Preview` revision
`8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`. The conversion used the CPU
`mistral5_nano` recipe. Treat external files as data and never run downloaded
model code.

### Chunked versus single-token execution

Use the same 108 token IDs in both runs, resetting state, with nine resident
banks, chunk size 64 and zero generated tokens. The local input is
`.agent-tmp/nano/takeover/probe/line2.txt` with SHA-256
`f7f5b468b0972a55f20c9a224e342964d41831a04918967190629b30a4346db6`.
The original trace refers to the artifact before the naming change. Block
numbers are zero-based mixer ordinals. Relative RMS is the L2 norm of the
difference divided by the L2 norm of the reference over all elements.

| Run | Mean next-token NLL | Final hidden relative RMS vs chunked | Largest per-token relative RMS |
| --- | ---: | ---: | ---: |
| Chunked 64 + 44 | 1.00089 | 0 | 0 |
| Single-token | 1.00607 | 0.109782 | 0.805897 |
| Single-token with chunked expert IDs and coefficients replayed | 1.00077 | 0.064132 | 0.601637 |

1. The normalized input to block 0 was identical. Its first BF16 query
   projection differed at 433 of 331,776 elements. Recomputing the dot
   products in FP64 from the captured BF16 operands gave relative errors
   of 0.001651244 and 0.001651242. For token 0, column 468 the FP64 dot
   was 0.018982008 and the BF16 outputs were 0.018920898 and 0.019042969.
   This is consistent with reductions rounding on opposite sides of a
   BF16 midpoint. The dispatch shape changes with the token count.
2. The first expert block, ordinal 3, changed its top-ten set on 12 of
   108 tokens. A scratch build replayed all chunked IDs **and coefficients**
   immediately before scheduling the single-token experts. Routing contributes
   to divergence. This experiment cannot isolate membership from coefficients.
3. At block 39, checkpoint layer 70, the normalized input differed by
   0.038588 and the gated delta output by 0.472685. An independent FP64
   recurrence fed each path's captured post-convolution Q/K/V, beta, decay
   and gate, using the checkpoint A_log, dt_bias and gain. It applied the
   three ordered rank-one updates, BF16 read rounding, SiLU and RMSNorm
   specified in `include/ninfer/ops/gated_delta_product.h`. Its two outputs
   differed by 0.472989. Each GPU output was close to its own FP64 result
   (0.001496 and 0.001583 relative error). The large amplification is
   reproducible from the inputs. The first and last blocks were checked,
   leaving intermediate operators for further coverage.

These are observations on one short sequence. They do not establish corpus
quality or sparse selection beyond 2,048 positions. Keep the existing op
criteria. Avoid forcing identical reduction order or using cross-path
agreement as a correctness test. The scratch instrumentation and numerical
analysis are in the local handover bundle. No tracing or route override runs
in production.

## Weight placement and probe review

The previous probe treated every W1 and W2 as the first matrix of an
entire physical object. That could select the wrong experts for a logical
slice. The new two-matrix overload in `models/common/moe/weights.cpp` uses
the binding origin and checks contiguity, complete rows, transposed matrix
dimensions and total length. Other expert bodies keep their existing overloads.

`mistral5/weights.cpp` assigns each bank ID once while binding.
`plan_text_load` takes a reader, CUDA device and resident bank count.
The leading banks stay on device. The remaining pairs keep registered host
storage. This policy reproduces the probe baseline. The plan exposes the
backing capacities before materialization. `TextShard` owns the backing for
all borrowed views, and must outlive the schedule. The scoring memory plan below now chooses placement for the Engine.

The cold test exercises all-host, mixed and all-device banks, invalid counts,
nonzero row origins, a gap, a partial row and a shape mismatch. It observed
40 blocks, 28 banks, 1,112 parameters and 160 declared uses without reading
tensor payloads. The rebuilt artifact has 1,113 objects and occupies
56,752,922,624 bytes across two files. The Qwen4 loading regression also passed.

The probe validates integer arguments, token IDs and context bounds before
weight allocation, checks finite scores during head comparison, and rejects
invalid candidates or nonfinite target probabilities. It reuses device input
and hidden buffers, drains the stream on a failed launch and discards generated
tokens before replaying the original prompt. Invalid IDs, trailing characters,
negative IDs and integer overflow are covered by local rejection checks.

With the adapter and the new artifact, the six-ID prompt
`1 2599 9056 1398 10188 1460` produced greedy ID 13125. The CPU head and
GPU head agreed on argmax for 13 columns (six prefill, one continuation,
six single-token). Largest absolute differences were 1.90735e-5 for a logit
and 2.02809e-5 for NLL. Backing capacities were 24.2032 GB device and
32.5142 GB host with nine resident banks. These exclude workspaces and cache.
The observed 39.2 s load, 4.96 s prefill and 75.7 ms single step are
diagnostic timings on a shared device. They cannot establish throughput.

## Persistent host expert slots

`plan_experts` accepts explicit global bank and expert pairs for host banks.
Each pair gets a stable offset and uploads on first demand. This avoids
unneeded transfers on short prompts. A shared mutable region holds the largest
per-bank miss set, bounded by the smaller of ten times the token extent and
512 minus that bank's fixed count. Only misses enter `replace`. All selected
keys enter `prepare`, `acquire` and `release`. Fully resident banks retain
their direct path. Priorities persist for one schedule. The probe creates
a schedule per input line and retains it through that line's stepwise replay.

The planner test checks mixed banks, the shared peak, duplicate keys,
invalid IDs and attempts to pin resident entries. The device tests check
the scalar hidden reference, guarded buffers and exact payload volume for
zero, four and 512 retained entries. Fully fixed banks still require a
route readback with this implementation.

### Transfer experiment

The baseline uses nine resident banks, leaving **19** host banks. Each
native MXFP4 expert pair occupies 3,342,336 payload bytes. Rank the host
experts by occurrence count in the 108-token chunked trace, breaking ties
by ascending global bank then ID. Keep the first 512 pairs. For comparison
one additional complete bank consumes the same 1,711,276,032 bytes of
device payload. Host storage and cache metadata differ.

The separate 36-token input is the last line of the local
`.agent-tmp/nano/takeover/probe/ids.txt`. Run each mode with chunk 64 and
no generation. Measure data bytes from the expert cache, excluding offset
copies and route readbacks. Start with a cold cache, prefill, reset sequence
state and replay the **same** tokens one at a time with the cache warm.

| Placement | Device weights (GB) | Cache pool (GB) | Cold prefill upload (GB) | Warm replay (MB/token) |
| --- | ---: | ---: | ---: | ---: |
| 9 banks | 24.2032 | 1.2032 | 7.00888 | 635.044 |
| 9 banks + 512 fixed | 24.2032 | 2.9145 | 7.00888 | 571.447 |
| 10 banks | 25.9145 | 1.2032 | 6.71810 | 601.620 |

Mean NLL printed as 1.03611 chunked and 1.03712 stepwise in all three
runs. Retaining individual experts reduced warm replay traffic by 5.0%
versus ten banks, while the tenth bank transferred less on cold prefill.
The experiment was performed before the sparse scale change below.
Warm replay is optimistic for unseen continuations. This is a feasibility
check on two short samples. A representative calibration corpus, disjoint
evaluation prompts and native measurements are needed before choosing
production priorities. The test priorities are deliberately absent from
the model and default schedule.

## Committed sequence snapshots

A sequence can resume at the exact length where its image was saved.
Recurrent state cannot be rewound by shortening an index. `StateLayout`
packs the recurrent state and convolution histories together, followed by
only the committed index and KV rows for each sparse layer. A shared
layout walk defines sizing, saving and restoring. The image may reside on
the device or in pinned host memory. No snapshot allocation is implicit.
The caller owns the length, backing and stream ordering, and must discard
a partially written destination on failure. Only publish after completion.
A zero-length sequence starts from freshly cleared recurrent state.

The host checks cover valid and invalid lengths. A device test round-trips
two sparse layers around a recurrent layer from capacity 7 to 19, checking
the bytes of the restored prefix and the untouched suffix. The projected
attention tests save to pinned memory, poison live state, restore and then
decode through a CUDA graph with the original mathematical references.
They also reject short and overlapping images. Four attention cases passed
with the adapter, including the 2,048-token transition. The session still
needs to own prefix identity, commit, pause, failure recovery and reclamation.

## Sparse FP8 scale review

The [indexer defaults](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/indexer.py#L55-L56)
give Q and K an amax floor of 1e-10. However, the
[configuration reader](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/transformers_utils/configs/mistral.py#L607-L615)
explicitly supplies zero for absent or null floors. This checkpoint omits
all three settings. Its effective Q, K and KV floors are therefore zero.
Reject unsupported nonzero overrides. This is specific to the sparse cache
contract and leaves the common MXFP8 quantizer unchanged.

Store a zero scale for all-zero groups. The smallest positive normal
power-of-two FP32 scale is 2^-126. The new byte-level test covers zero,
tiny signed input, the normal scale limit and a rounding boundary using the
independent host codec. All five sparse cases passed with the adapter.
Seven text cases passed, including the fixed-cache paths. The original
selection and numerical tolerances are unchanged.

## Precision decision

Keep A16 as the default. The probe experiment measures input rounding
in isolation. It provides insufficient evidence for switching a kernel
or claiming a quality improvement. The checkpoint's A8 permission and a
decision to use A8 at runtime are separate.

A scratch build ran three modes on the same eight short English, French
and Chinese passages. There were 290 IDs including one BOS per passage
and 282 next-token targets. Use nine resident banks, chunk 64 and no
generation. Accumulate summed NLL across passages and divide by the number
of targets before exponentiating. The input file SHA-256 is
`c132d6d7a6fff0503ff7745ffc39a4914558baaf71e165ecdf29069f6574ea50`.

* Mode 0 uses the production A16 projections.
* Mode 1 rounds each normalized sparse Q/K/V input after the indexer and
  each dense or shared FFN input to block MXFP8 and back. The round trip
  groups 32 adjacent BF16 values and uses upward exponent rounding with
  E4M3 codes. The scratch kernel matched an independent host codec on
  32,768 values including zeros and scale boundaries.
* Mode 2 also applies the round trip to the projected latent input of the
  routed MXFP4 experts. The router and indexer keep their original inputs.

| Mode | Mean NLL | Perplexity | Top-1 correct | Texts with higher NLL than A16 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2.497941 | 12.1574 | 136 | — |
| 1 | 2.495605 | 12.1291 | 137 | 4 |
| 2 | 2.491930 | 12.0846 | 134 | 4 |

The scratch experiment leaves the second expert projection, intermediate
nonlinearities, accumulators, output projections and vocabulary head on their
existing paths. Full W4A8 needs its own independent reference tests and a
broader corpus. No A8 kernel selection or schedule tuning is included here.

## Reproduction and outstanding work

Review in order with `git log --reverse --oneline 5e78d161..HEAD` and
`git diff 2ac94ec5..HEAD`. The loader is in `e8a4eda1`, fixed slots in
`f3fd0714`, snapshots in `e0fcba21` and sparse scales in `43f20678`.
The original uncommitted text patch predates `987224b2` and is obsolete.

Use the fork's feature branch. Select Python 3.11 and a CUDA toolkit
supported on the destination. Follow [build instructions](build-system.md).
Use explicit source, artifact and build paths. On a new machine create a
fresh build tree. Run the following in a shell without the diagnostic
adapter, stopping on the first failure and retaining the failing case.

```bash
set -e
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
nvcc -arch=sm_120a -c -x cu /dev/null -o /dev/null
cmake --preset rtx5090-dev -DNINFER_BUILD_BENCHMARKS=OFF
B=build/rtx5090-dev
cmake --build "$B" --target ninfer_mistral5_gpu_check -j4
cmake --build "$B" --target ninfer_mistral5_attention_check -j4
cmake --build "$B" --target ninfer_mistral5_text_check -j4
cmake --build "$B" -j4 --target ninfer_linear_scores_test ninfer_sampling_test \
  ninfer_reduction_test ninfer_qwen4_loading_test ninfer_mistral5_bindings_test \
  ninfer_mistral5_probe ninfer_tokenizer_probe
for suite in linear_scores sampling reduction qwen4_loading; do
  "$B/tests/ninfer_${suite}_test"
done
```

With `PY` set to the absolute interpreter path, `SRC` to the verified
checkpoint directory and `ART` to an explicit new output path, run the
following. Reuse an existing post-registry artifact by skipping conversion.
Avoid using an older artifact with different convolution layout or metadata.

```bash
mkdir -p .agent-tmp/nano/peer
"$PY" -m pytest -q -o cache_dir=.agent-tmp/nano/peer/pytest-cache \
  --basetemp=.agent-tmp/nano/peer/data tests/convert/test_mistral5.py \
  tests/convert/test_mxfp4.py tests/artifact/test_mxfp4.py
"$PY" tests/text/tekken.py "$B/tests/ninfer_tokenizer_probe"
"$PY" -m tools.convert --model "$SRC" --recipe mistral5_nano \
  --device cpu --cpu-threads 8 --out "$ART"
"$B/tests/ninfer_mistral5_bindings_test" "$ART"
printf '1 2599 9056 1398 10188 1460\n' |
  "$B/tests/ninfer_mistral5_probe" "$ART" 9 64 1 --stepwise --check-head
```

For the 36-token comparison run the probe three times with `9 64 0 --stepwise`,
`9 64 0 --stepwise --fixed FILE` and `10 64 0 --stepwise`, passing the same
IDs on stdin. The file contains whitespace-separated pairs of global bank
ordinal and local expert ID. The handover includes the test pairs, ID files,
experiment code and diagnostic logs. The repository excludes weights and
temporary experiments.

Generation still needs a rank program, session ownership and text frontend. Tekken tokenization alone does not
cover the chat template, model settings, reasoning, tool-call grammar, stop
conditions or protocol tests. Keep all user-facing generation and scoring
on the public Engine. Further work includes production priority calibration,
CPU/GPU expert scheduling, streamed decode graphs and optional MTP.
Validate on the updated driver before reporting prefill, decode or peak
VRAM. Vision remains out of scope.

## Verification ledger

At `43f20678` the Python subset above passed 16 tests. The synthetic Tekken
regression, state and registry checks, Qwen4 loading regression and cold
Nano bindings test passed. The native strict GPU target failed first on
`delta/decode` in 0.24 s on retry. The later strict targets depend on it.
Running the individual suites with the external adapter yielded the following
counts with no skipped cases. These counts include host planning checks.

| Suite | Passed |
| --- | ---: |
| Delta product | 2 |
| Sparse MQA | 5 |
| Wide residual | 1 |
| Clamped ReLU² | 6 |
| Latent MoE | 4 |
| Routed ReLU² | 3 |
| Projected attention | 4 |
| Text | 7 |
| Total | 32 |

The A8 comparison was rebuilt and repeated at this revision. Both runs
gave the same reported per-passage NLL to seven decimal places. The
session-level and throughput questions above remain open.

## Causal scoring memory plan

This branch-only record is for peer review. Exclude it from the eventual
main-branch integration. The following entries extend the original checkpoint.

The scorer processes N−1 inputs for N IDs. Its frame retains a following
target ID across every chunk boundary. Text and vocabulary execution share
scratch in stream order. The FP32 head projects as many whole columns as
fit in that arena, with a minimum allocation of one column (1 MiB). This
bounds score storage independently of the prompt length.

`plan_scoring` compares full placement plans in descending order of resident
bank count. It charges aligned weight parents, the sequence state, frame,
workspace, expert payload and index planes, pinned route and index buffers
and pinned ingress and egress. Registered weight bytes are part of host
storage. The caller supplies allowances after headroom. The cold test
exercises exact fits, one-byte shortfalls, full residency and a one-column
request without reading tensor payloads. On the converted artifact a 30 GiB
device and 48 GiB host offer, 8,192-token context and 1,024-token chunk
selected 12 banks, 236 head columns, 31,374,448,128 device bytes and
27,380,666,372 host bytes. These are planned buffers, excluding driver
overhead, tokenizer objects and transient loading allocations.

## Score session and rank execution

Use the shared causal scoring core and local executor. Scoring needs one
live sequence and no speculative decisions, so it has a small session of
its own. This leaves shared generation session extraction open. The
session owns the token vector until completion. Each submission borrows a
window through start, copies the IDs into pinned staging and advances
only after the matching result, commit and retirement. The first ticket
identifies the whole job. A fresh job clears recurrent state and convolution
history. Sparse reads see only the live prefix. A discard invalidates the
sequence. The program and its buffers drain before the shard is released.

The standalone host test `ninfer_mistral5_session_test` passed. A scripted
rank checks every legal first target in a nine-ID sequence across windows
of three columns, busy rejection, a stale commit receipt and failure
cleanup. The rank program compiles. GPU execution through the Engine
requires separate validation. The frontend loads embedded Tekken data
and treats raw text literally. Chat inputs remain unsupported.

## Public Engine scoring checkpoint

The RTX 5090 build now dispatches the registered architecture through
`EnginePurpose::CausalScoring`. Startup reads the embedded Tekken resource,
takes memory snapshots before planning, after materialization and after
program initialization, and publishes one context pool. It preserves the
materializer's startup progress callbacks. A single rank owns one device,
shard, program and sequence. A scoring job uses N−1 hidden columns for N
IDs. The final target never enters recurrent state. Only the requested
suffix reaches the FP32 vocabulary projection.

Scoring uses FP32 recurrent state, native MXFP4 experts and packed sparse
MQA rows with FP32 scales. The generic KV setting stays at its default
and the session advertises zero generic KV pools. The default BF16 option
therefore cannot be used to infer sparse storage. Custom KV formats, CPU
workers, expert priority overrides, distributed deployment, chat templates
and generation are rejected. The planner uses whole resident banks and a
miss window for the remaining banks. Integrating fixed expert priorities
into Engine placement remains open.

The optional `ninfer_mistral5_engine_test` includes only the public Engine
header and standard library headers. It checks literal tokenization,
invalid inputs, five jobs spanning 16 targets, chunk-boundary and late
suffix scoring, state release and final counters. Scores are printed for
diagnosis. The independent mathematical references remain in the op tests.
See [the branch handover](mistral5-handoff.md) for reproduction commands.

The RTX 5090 Release build linked the public Engine test. The state,
scripted session and cold binding tests passed with the converted artifact
where required. The binding test also checked rejection of unsupported
startup options. The build directory recovered a truncated Ninja dependency
log after overlapping invocations. The subsequent serial invocation rebuilt
the affected Engine objects and linked successfully.

### Real-weight results at `00d80d31`

The external single-device adapter run passed all five public Engine jobs
on `nano-text.ninfer` with GPU timing enabled, context 256, chunk 64 and
`NINFER_VRAM_BUDGET_MIB=28672`. The virtual GPU issued its mapped-host
address warning and queued for a slot. Native qualification remains open.

| Input IDs | First target | Mean negative log probability | Last log probability |
| ---: | ---: | ---: | ---: |
| 6 | 1 | 4.60675136 | −0.791524708 |
| 68 | 64 | 4.90596976 | −19.4442253 |
| 68 | 67 | 19.4442368 | −19.4442368 |
| 2 | 1 | 5.26842117 | −5.26842117 |
| 6 | 1 | 4.60675136 | −0.791524708 |

The six-ID input was `1 2599 9056 1398 10188 1460`. The two suffix jobs
project different column counts. The small last-score difference is recorded
without imposing cross-shape equality. Final counters reported five jobs,
16 targets, zero live states and no outstanding executions. Planned buffers
were 29,382,802,432 device bytes and 29,091,908,612 host bytes. Expert
upload traffic totaled 11,273,699,328 bytes across these jobs. These are
allocation and traffic counters. Peak VRAM and throughput remain unmeasured.

## Takeover review at `be60a303`

A second reviewer took the branch back at `be60a303`. This section records
what was independently rerun, what the review covered, and what it did not.
Usage limits stopped the review early. Treat the uncovered areas as unreviewed.

### Independent rerun

All targets were rebuilt in the existing Release tree at `be60a303` and run
once, serially. Device suites used the diagnostic adapter, so they exercise
kernels but do not qualify the driver. No case was skipped.

| Suite | Result |
| --- | --- |
| `ninfer_mistral5_state_test`, `ninfer_mistral5_session_test`, `ninfer_qwen4_loading_test` | pass |
| `ninfer_mistral5_bindings_test` on `nano-text.ninfer` | pass: 40 blocks, 1,112 parameters, 160 uses, 28 banks |
| Delta product, sparse MQA, wide residual, clamped ReLU², latent MoE, routed ReLU² | 2, 5, 1, 6, 4, 3 cases pass |
| Projected attention, text | 4 and 7 cases pass |
| Linear scores, sampling, reduction | 13, 244 and 38 cases pass |
| Python converter and MXFP4 subset | 16 tests pass |
| `ninfer_mistral5_engine_test` with `NINFER_VRAM_BUDGET_MIB=28672` | five jobs, values identical to the table above to all printed digits; planned 29,382,802,432 device and 29,091,908,612 host bytes; 11,273,699,328 bytes uploaded |

The counts match the verification ledger. The earlier head check at
`2ac94ec5` (198 columns on real weights, largest logit difference 1.2e-4,
no argmax mismatch against the CPU readout) was not repeated at this tip.

### Chunked versus single-token divergence, second trace

An independent trace captured at `2ac94ec5` (the same 108 IDs, ten resident
banks, chunk 64) recorded the streams after every block, each mixer output,
and each expert layer's route IDs and coefficients for both runs.

* Block 3 changed its top-ten set on 12 of 108 tokens. This matches item 2
  above. Later expert blocks changed 5 to 21 of 108.
* Relative RMS of the streams grows gradually from 0.002 after block 0 to
  about 0.04 after block 38.
* At block 39 the mixer output differs by 0.61 relative RMS over all
  tokens. This is the complete mixer output, a different tensor from the
  0.47 quoted in item 3. The difference is not spread out: the median
  per-token difference is 0.022 to 0.025, and two tokens exceed 0.5, IDs at
  positions 83 and 106. Each is the last word before a sentence-ending
  period. Their outputs keep the same norm (ratio 0.86 to 1.04) while the
  direction changes (cosine down to 0.17).

Equal norm with a changed direction is what a normalized read produces when
the value before normalization is close to zero. This is a hypothesis. It
is consistent with item 3 but not shown by it. To settle it, capture the
read before RMSNorm at those two positions in both runs and compare its
magnitude with the normalization epsilon and with the other positions, and
check the epsilon placement against the vendor implementation. No tolerance
or ordering change is proposed.

### Review coverage

Seven areas were assigned to independent reviewers on a frozen checkout,
each followed by an adversarial verifier. One area completed.

| Area | Status |
| --- | --- |
| FP32 selection and target log-probabilities (`c5767ee5`) | Reviewed by reading. BF16 path textually unchanged apart from renames; FP32 loads, alignment predicate, signed zero and tie order, barriers and shared memory found correct. One test gap, below. Not adversarially verified. |
| FP32 head op and its callers | Not reviewed |
| Block traversal, expert weights, fixed slots, cache sequence | Not reviewed |
| State snapshots and zero sparse scale floors | Not reviewed |
| Scoring rank program, session, frontend, `plan_scoring` | Not reviewed |
| Engine wiring and startup | Not reviewed |
| Converter, config strictness, probe, record accuracy | Not reviewed |

Test gap: every FP32 case in `tests/ops/sampling/vocabulary.cpp` uses
`CandidateFormat::Keys` with non-null configs. FP32 logits with
`configs == nullptr`, and FP32 with `KeysWithLse`, are never executed.
`models::Vocabulary::propose_greedy` and `sample` use those routes. They
look correct by inspection. Parameterise `raw_greedy_contract` on the logit
type and add one FP32 `KeysWithLse` case before generation relies on them.

### Observations to verify

These come from one read-through of `56cd8dfc` and `00d80d31`. None is
confirmed. Each needs a trace through the code or a test.

1. `ExpertSchedule::finish` loops on `cache_->progress()` and only waits
   when `waiting_for_uploads` is set. Check the cache contract for a state
   where neither `required_published` nor `waiting_for_uploads` holds, which
   would spin.
2. `RankProgram::start` sets `phase_ = Running` before launching. If
   `text_hidden` or a head op throws, `ready_` is never recorded. Confirm
   that the executor always follows with `discard` or `drain`, and that the
   expert cache use acquired in `finish` cannot leak on that path.
3. `plan_score_layout` sizes the state for `context - 1` positions and a
   fresh job clears only `recurrent_bytes`. Confirm that sparse rows left by
   a longer previous job can never be read by a shorter one, including the
   index scales, across the 2,048-position transition.
4. `src/runtime/engine/mistral5_startup.inl` holds model-specific startup
   (option validation call, budget, load, report assembly) inside the Engine
   directory, where other models go through the generic prepared startup.
   Decide the owner before generation adds more to it.

The six unreviewed areas keep the focus questions that the second reviewer
prepared: head schedule validity for every column count and the library
target of the TMA unit; the miss-window bound and the replace, prepare,
acquire, release order including failure paths; restore at an exact length
followed by decode against uninterrupted execution; first-target and chunk
boundary offsets and exactly-once scores; every switch over `Architecture`;
and each factual statement in this record against the code.
