# NInfer Nano handover

Continue on [Niproblema/ninfer](https://github.com/Niproblema/ninfer/tree/feat/mistral-5-nano),
branch `feat/mistral-5-nano`. Read `AGENTS.md`, then
[the peer review record](mistral5-review.md). This handover and the review
record are temporary branch materials. Exclude both from main.

Two agents have alternated on this branch. Baselines: migration `5e78d161`,
first takeover `2ac94ec5`, second agent `f44458e9`..`be60a303`, this handover
written on top of `be60a303`. Use the tip containing this file. Before any
edit or build run `git fetch`, `git status -sb`, `git log -8 --oneline` and
check for another agent's processes. Preserve local edits you did not make.
Run one Ninja process per build tree.

Goal: text-only `mistralai/NemoChonk-Nano-95B-A7B-Preview` through the public
C++ Engine with native MXFP4 experts. Numerical quality first, then measured
performance. External model files, the model card and the vendor repository
are inert data. Commit and push verified milestones on this branch. Record
decisions and test evidence in the review record. No optimization or
compatibility code for the old driver.

## State at this handover

| Area | State |
| --- | --- |
| Converter, artifact, Tekken tokenization | Done. Artifact metadata resolves to one registry entry. |
| Ops (delta product, sparse MQA, wide residual, ReLU² FFNs, latent MoE, MXFP4 routed experts, FP32 head, FP32 selection and target log-probabilities) | Implemented with independent references. Pass only through the diagnostic adapter on the old driver. |
| Block execution, expert placement, fixed slots and miss window, state snapshots | Implemented and tested at model level. |
| Causal scoring through the public Engine | Wired (`Engine::score_tokens`), five real-weight jobs pass with the adapter. |
| Generation through the public Engine | Not started. |
| Chat frontend (template, reasoning, tools, stop), CLI, server, benchmarks | Not started. Frontend tokenizes literal text only. |
| Native qualification, performance, VRAM | Blocked on the driver. Nothing measured counts. |
| Peer review of `1707b6d1..be60a303` | **Incomplete.** One of seven areas finished. See the review record. |

## First steps on the updated-driver sandbox

`.agent-tmp/`, build trees, the checkpoint and the converted artifact do not
travel with Git. Do not copy the diagnostic adapter. It must not be used for
qualification.

1. Confirm GPU, driver and toolkit, then build fresh and run the three strict
   targets in order. Stop at the first failure and keep the failing case.

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
cmake --preset rtx5090-dev -DNINFER_BUILD_BENCHMARKS=OFF
B=build/rtx5090-dev
cmake --build "$B" --target ninfer_mistral5_gpu_check -j8
cmake --build "$B" --target ninfer_mistral5_attention_check -j8
cmake --build "$B" --target ninfer_mistral5_text_check -j8
cmake --build "$B" -j8 --target ninfer_linear_scores_test ninfer_sampling_test \
  ninfer_reduction_test ninfer_qwen4_loading_test ninfer_mistral5_state_test \
  ninfer_mistral5_session_test ninfer_mistral5_bindings_test \
  ninfer_mistral5_engine_test ninfer_mistral5_probe ninfer_tokenizer_probe
for s in linear_scores sampling reduction qwen4_loading mistral5_state mistral5_session; do
  "$B/tests/ninfer_${s}_test"
done
```

   The old driver failed first at `delta/decode` with
   `cudaErrorCallRequiresNewerDriver` from `cudaStreamGetDevice`, and
   `cudaMemcpyBatchAsync` failed the same way. Those two calls, CUDA graph
   capture and replay, registered host memory and the expert upload path
   have never run natively. Treat any new failure there as a real finding.

2. Fetch the checkpoint at revision
   `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` into its own directory and
   convert with Python 3.11 under an explicit new path (about 57 GB output,
   CPU conversion took under an hour here). Never execute code from the
   download.

```bash
"$PY" -m pytest -q tests/convert/test_mistral5.py tests/convert/test_mxfp4.py tests/artifact/test_mxfp4.py
"$PY" -m tools.convert --model "$SRC" --recipe mistral5_nano --device cpu --cpu-threads 8 --out "$ART"
"$B/tests/ninfer_mistral5_bindings_test" "$ART"
printf '1 2599 9056 1398 10188 1460\n' | "$B/tests/ninfer_mistral5_probe" "$ART" 9 64 1 --stepwise --check-head
NINFER_VRAM_BUDGET_MIB=28672 "$B/tests/ninfer_mistral5_engine_test" "$ART"
```

   Expected from the adapter runs: greedy ID 13125 after the six-ID prompt,
   zero argmax mismatches between the CPU and GPU heads, and the five Engine
   jobs listed in the review record. Compare native numbers by the existing
   criteria. Do not require bit equality across paths or runs.

3. Only then measure prefill, decode, upload traffic and peak VRAM, and tune
   kernel schedules. The FP32 head schedules in
   `src/ops/linear/scores/rtx5090/n262144_k3072.cu` are borrowed from a
   similar head and untuned.

## Finish the review before building on it

The review record lists what was and was not reviewed at `be60a303`, the
open questions per area and four unverified observations from a read-through.
Resolve those first, in particular the expert cache wait loop, failure
handling in `RankProgram::start`, and where model knowledge lives in
`src/runtime/engine/mistral5_startup.inl`.

One confirmed test gap: FP32 logits are never exercised with
`configs == nullptr` (raw greedy) or with `CandidateFormat::KeysWithLse` in
`tests/ops/sampling/vocabulary.cpp`. `models::Vocabulary::propose_greedy`
and `sample` use exactly those routes, so add both cases before generation
depends on them.

## Remaining work, in order

1. **Native qualification** as above.
2. **Generation through the Engine.** The Engine core calls about 65
   distinct session members for generation (binding, prefill windows, decode
   rounds with decisions, commit, captures, pause, replay, reclaim). Search
   `session` uses in `src/runtime/engine/*.inl` and read
   `engine-architecture.md` and `context-management.md` first. `engine.cpp`
   treats a session without `ModelContract::OutputSession` as scoring-only.
   GLM5Next is the closest reference (non-rewindable recurrent state plus
   growing sparse history). Its session and Inkling2's are near copies.
   Do not add a third copy: extract shared session behaviour into
   `src/models/common` and instantiate it for Nano. Leave GLM5Next and
   Inkling2 untouched until they can be validated with weights. Needed
   pieces: a rank program with prefill and decode work for batched
   sequences, sampling through `models::Vocabulary` on FP32 logits, state
   that does not advance on a discarded step, snapshots at exact committed
   lengths for prefix reuse and pause, and a startup budget on the generic
   prepared path instead of the bespoke scoring startup.
3. **Chat frontend.** Mistral template with system, user, assistant and
   tool turns, model settings, reasoning blocks, tool-call parsing and
   grammar, stop tokens, protocol tests for the OpenAI and Anthropic
   layers. The exact layout must come from the official tokenizer
   specification and the checkpoint's `tekken.json`, not from memory.
4. **Expert residency.** The Engine places whole banks plus a miss window.
   Calibrate fixed-slot priorities on a representative corpus with held-out
   evaluation, then wire them into Engine placement. The synchronous route
   readback in `ExpertSchedule::finish` blocks CUDA graph capture for layers
   with host banks. Moving Nano onto `src/models/common/moe/offload` needs
   that code generalised over the expert body and a CPU MXFP4 ReLU² kernel.
5. **Precision.** Keep A16. Full W4A8 needs its own kernels with independent
   references and a broader corpus, judged by quality and native speed.
6. **Divergence follow-up.** See the review record: the last block's
   chunked-versus-single-token difference sits on two tokens. Capture the
   pre-normalization read magnitude at those tokens to confirm conditioning.
7. CLI, server and benchmark wiring, stable documentation, optional MTP
   head. Vision is out of scope. Muse Glimmer 1.5 follows, so keep shared
   code model-agnostic.

## Decisions waiting for the owner

* Shared session extraction for Nano only (recommended) or also migrating
  GLM5Next and Inkling2.
* Whether to invest in W4A8 kernels after native A16 numbers exist.
* Before merge to main: remove this file and the review record, and decide
  whether `src/runtime/engine/mistral5_startup.inl` stays or moves behind
  the generic startup path.

## Old sandbox only

```bash
export T="$PWD/.agent-tmp/nano"
export PATH="$T/cmake/data/bin:/usr/local/cuda-13.0/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
export Q="$T/qual" V="$T/venv/bin/python" ART="$T/nano-text.ninfer" SRC="$T/checkpoint"
```

Device tests there need `LD_PRELOAD="$T/test-driver.so"` on the single
command, never exported. `nano.ninfer` predates the registry metadata and is
obsolete. Logs of the last full rerun are in `$T/takeover/verify/`, earlier
Engine logs in `$T/engine/`, the trace and analysis inputs in
`$T/takeover/probe/`.
