# NInfer Nano review and restart

Continue on [Niproblema/ninfer](https://github.com/Niproblema/ninfer/tree/feat/mistral-5-nano),
branch `feat/mistral-5-nano`. Read `AGENTS.md` and
[the peer review document](https://github.com/Niproblema/ninfer/blob/feat/mistral-5-nano/docs/maintainer/mistral5-review.md).
The original migration baseline was `5e78d161`, the takeover was `2ac94ec5`,
and the previous review checkpoint was `7e0abbcb`. This handover and the
review document are temporary branch materials. Exclude both from main.
Use the tip containing this file and inspect any subsequent commits.
The original uncommitted patch was superseded by `987224b2`. Do not apply it.
Check status and review subsequent commits when resuming. Preserve local edits.

Continue toward text-only `mistralai/NemoChonk-Nano-95B-A7B-Preview`
with native MXFP4 experts. Prioritize numerical quality and measured
performance. Use the public C++ Engine for the product. Keep external model
files inert. Commit and push verified milestones on this feature branch.
Document decisions and test evidence for other agents in the peer review
record. No optimization or compatibility code for the old driver.

## On the existing sandbox

Run from the checkout root. The preferred Python path in AGENTS.md is absent.
The local virtual environment uses verified Python 3.11.18.

```bash
export T="$PWD/.agent-tmp/nano"
export TMPDIR="$T" PATH="$T/bin:/usr/local/cuda-13.0/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$T" CUDA_CACHE_PATH="$T/cuda-cache"
export Q="$T/qual" V="$T/venv/bin/python"
export ART="$T/nano-text.ninfer" SRC="$T/checkpoint"
git status -sb
git log -8 --oneline
"$V" --version
cmake --build "$Q" -j4 --target ninfer_mistral5_state_test ninfer_mistral5_bindings_test ninfer_mistral5_session_test ninfer_mistral5_engine_test
"$Q/tests/ninfer_mistral5_session_test"
"$Q/tests/ninfer_mistral5_state_test"
"$Q/tests/ninfer_mistral5_bindings_test" "$ART"
```

The current artifact is **nano-text.ninfer** with its matching
`.part-0001`. The older nano.ninfer predates the registry change.
The pinned source and converted artifact are already here. The real-weight
probe is a validation tool. Public Engine causal scoring is wired. Generation is pending.

The original 5090 exposed 32,607 MiB and driver 580.178.04. A native run
of `ninfer_mistral5_gpu_check` stopped at `delta/decode` because
`cudaStreamGetDevice` required a newer driver. The adapter in the old
sandbox only supports diagnostics. Keep it disabled for qualification.
Use the fresh-build procedure in the review document after the environment
update. Run the three strict targets in order and retain the first failure.
The other sandbox's .agent-tmp directory and build tree do not travel
with Git. For a fresh host use the pinned revision in the review and
explicitly reconvert under a new path.

## Latest changes

- `2a9c8dca` budgets one scoring sequence, resident and registered host
  banks, upload window, pinned staging and shared mixer and FP32 head scratch.
- `56cd8dfc` adds a single-frame rank program, score session, offset and
  retirement tests and literal Tekken tokenization.
- `00d80d31` wires RTX 5090 startup and the public `Engine::score_tokens`
  through the existing causal core and local executor. See the final
  section of the peer review document for the numerical results. The five
  real-weight jobs passed with the external test adapter. Native qualification
  remains blocked by the driver.
  The test uses an explicit path and five jobs. The 28 GiB cap is a
  reproducible test input. Run this command on a supported driver.

```bash
NINFER_VRAM_BUDGET_MIB=28672 "$Q/tests/ninfer_mistral5_engine_test" "$ART"
```

On the current sandbox only, the diagnostic invocation adds
`LD_PRELOAD="$T/test-driver.so"` to that command. Do not export it globally.
Keep all new scratch files under `.agent-tmp/nano/`. The latest logs are
in `$T/engine/`. Run only one Ninja process per build tree.

## What to examine next

1. Review the loader, zero FP8 floor, fixed cache slots and state snapshots.
   Confirm native kernel, graph, upload and head behavior on the updated GPU.
2. Review single-device scoring startup, resource reporting and the
   first-target and retirement contracts. Integrate generation through the
   public Engine. Add decode work, sampling, output handling, request
   lifecycle and pause and restore around the existing snapshots.
   Keep the exact committed prefix length with each snapshot.
3. Reuse shared session behavior where practical. The existing GLM and
   Inkling models were left untouched. Complete Tekken chat formatting,
   reasoning controls, tools, stop semantics and protocol tests.
4. Keep A16 while evaluating full W4A8 independently. Calibrate expert
   priorities on a representative corpus before adopting defaults. The
   Engine currently places whole banks. Wire per-layer permutations to
   the existing fixed slots with a bounded miss window and test uploads
   on held-out IDs. The probe already accepts `--fixed FILE`. Validate
   end-to-end generation and scoring before benchmarking tokens/s and VRAM.
   Streamed graphs, CPU offload and MTP are open.

The local archive contains the review, trace and A8 experiment sources,
small inputs and logs. See `review/README.md` in the archive. The scripts
are diagnostics for peer review. Raw weights, build products, credentials
and activation dumps are excluded.
