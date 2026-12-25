# Patch series of this fork

Base: upstream `18e1bd7e5`. The fork is 76 commits in 23 series (0-22) plus one docs commit per rebase, ordered so that the generic, low-risk changes come
first and each feature series can be dropped or replaced on its own when upstream absorbs it. Titles follow
upstream's `<module> : <title>` / `CUDA: ...` / `HIP: ...` style. FORK.md has the full table of runtime switches.

How to use this when upstream moves:

- Rebase series by series (`git rebase --onto <new-base> <first commit of the series>^ <last commit>` into a scratch
  branch, or a todo list through `GIT_SEQUENCE_EDITOR`). A series that upstream absorbed is dropped whole; the
  commits after it do not depend on it unless the table below says so.
- The two documentation commits at the end (docs, kernel-research) touch no code and never conflict with upstream.
- "depends on" was checked with `git merge-tree`: every series applies alone onto the base and the stack applies
  with it dropped, except the pairs listed, where the conflict is two insertions on adjacent lines (resolve by
  keeping the surviving side) or, for 6 on 5, the shared declarations.
- Every switch that is off by default leaves upstream's code path unchanged, so turning all of them off (and the
  default-on ones to `0`) is the way to tell a fork bug from an upstream bug.

| # | series | commits | depends on |
|---|---|---|---|
| 0 | upstream backport: `CUDA: pad` | 1 | - |
| 1 | tests | 5 | - |
| 2 | profiling tools | 4 | - |
| 3 | RDNA 3.5 changes for any model | 3 | - (its Q8_1 activation cache was dropped at the rebase onto 18e1bd7e5, see series 21) |
| 4 | Inkling 2 fusions and glue kernels | 3 | - |
| 5 | Inkling 2 decode and verify attention | 4 | - |
| 6 | Inkling 2 prefill attention | 4 | 5 (shared `fattn-inkling.cuh` declarations and dispatch lines in `fattn.cu`); 3 (textual: the flags cache sits next to the Q8_1 cache in `common-context.cuh` / `ggml-cuda.cu`) |
| 7 | MoE and dense matmuls on RDNA 3.5 | 2 | - |
| 8 | KV cache | 1 | - |
| 9 | speculative decoding | 4 | 8 (textual: adjacent lines in `tests/CMakeLists.txt`) |
| 10 | server context checkpoints | 1 | - |
| 11 | K/V row lists on AMD (qwen4exp QSA) | 4 | - |
| 12 | docs (FORK.md, FORK-QSA.md, this file) | 1 | all |
| 13 | kernel-research (out of tree) | 1 | - |
| 14 | qwen4exp prompt batches on RDNA 3.5 | 7 | - (added on top after the reshape; its docs commit touches FORK.md) |
| 15 | analysis tools (routing dump, DSpark top-k log) | 2 | - (added on top on 2026-12-11) |
| 16 | get_rows for many short rows | 2 | - |
| 17 | kernel-research: Inkling 2 DSpark notes, docs | 2 | 13 (same directory); the docs commit touches FORK.md and this file |
| 18 | LoRA adapters: cheaper deltas, merged copies, server switches | 8 | - (added on top on 2026-12-12; the docs commit touches FORK.md and this file) |
| 19 | dense Q8_0 prompt matmuls on the fp16 WMMA (RDNA 3.5) | 4 | - (added on top on 2026-12-14; the docs commit touches FORK.md and this file; `fusion.cu` gains one matcher in front of the others) |
| 21 | housekeeping: docs of the removal of the Q8_1 activation cache | 1 | - (touches FORK.md and this file) |
| 20 | MiniCPM5-15B-A2.5B: router and expert-sum fusions, GQA attention, expert matmuls on the fp16 WMMA | 8 | 19 (the expert kernel is in `mmq-f16-wmma.cu` and uses its staging); added on top on 2026-12-15, after the rebase docs commit; its docs commit touches FORK.md and this file |
| 22 | NemoChonk Nano: tests, tiny f32 matmuls of static hyper-connections | 3 | - (added on top on 2026-12-22, after the rebase onto 18e1bd7e5; its docs commit touches FORK.md and this file) |

## 0. Upstream backport

- `CUDA: pad: one thread per element for rows narrower than a block` (author realugbun, kept)

A flat grid for non-circular pads of rows narrower than half a block. Drop it when upstream has it.

## 1. Tests

- `tests : add test-flash-attn-indexed-bias`
- `tests : test-backend-ops: FLASH_ATTN_EXT cases at Inkling 2 Mini shapes`
- `tests : test-backend-ops: MUL_MAT and MUL_MAT_ID cases at Inkling 2 Mini shapes`
- `tests : test-backend-ops: MUL_MAT_VEC_SHARED`
- `tests : test-backend-ops: K/V row list attention at qwen4exp QSA shapes`

Only ggml API, no fork code: they pass on upstream's kernels and are what every later series is checked with. Put first
so that a feature series can be dropped without losing its tests.

Switches: `FA_PERF_INDEXED_BIAS=1|2|3` (perf cases: add an indexed bias; 2 causal mask + banded indices; 3 the
model's 1025 bins), `TEST_INDEXED_BIAS_DUMP=<file>`, `TEST_INDEXED_BIAS_REPLAY=<n>`; three random cases of
test-flash-attn-indexed-bias only run with `GGML_CUDA_FATTN_INKLING_SMALL_SHORT` set.

Upstreamability gaps: test-flash-attn-indexed-bias is a standalone test next to test-backend-ops; upstream would want
its shapes as `test_flash_attn_ext_bias_indexed` cases (the cache layout through a permute, GQA 24/8, one sequence)
rather than a new binary, and no environment variables in tests. The perf cases are shaped after one model.

## 2. Profiling tools

- `CUDA: op statistics and step timing for profiling (GGML_CUDA_OP_STATS, GGML_CUDA_STEP_TIMING)`
- `CUDA: MUL_MAT_ID routing statistics (GGML_CUDA_MMID_ROUTE_STATS)`
- `llama : per-ubatch phase timing (LLAMA_UBATCH_TIMING)`
- `speculative : include the time of process() in the stats line`

All off by default (the speculative one only adds a field to an existing log line). `GGML_CUDA_OP_STATS=1|2`,
`_SHAPES`, `_TRACE=<n>`, `_SKIP=<n>`; `GGML_CUDA_STEP_TIMING=1`; `GGML_CUDA_MMID_ROUTE_STATS=1`; `LLAMA_UBATCH_TIMING=1`.
No tests (logging only).

Upstreamability gaps: upstream leaves per-op profiling to external tools (rocprof, nsys); a per-op profiler in the dispatch loop of `ggml-cuda.cu` (a few hundred lines, a `std::map` and a mutex)
would need a case that external tools cannot make. Kernel counting under capture is HIP-only. Most likely kept
out of tree for good; the hooks in `ggml_cuda_graph_evaluate_and_capture` are where rebases conflict. The routing
statistics sit in `ggml_cuda_mul_mat_id`, which upstream moved to `mm.cu` (#34513).

## 3. RDNA 3.5 changes for any model

- `HIP: mmq: 16-column tiles for MUL_MAT_ID on RDNA3.5` (no switch)
- `HIP: mmvq: Q8_0 MUL_MAT_ID on MMQ from 4 tokens on RDNA3.5` (`GGML_CUDA_MMID_Q8_MMQ_MIN`, default 4)
- `HIP: fattn-vec: keep the null check of the mask pointer with an indexed bias` (no switch)

Tests: `-o MUL_MAT_ID`, `-o MUL_MAT_VEC_SHARED`, `perf -o FLASH_ATTN_EXT` with `FA_PERF_INDEXED_BIAS=1` (see the
commit). All three are bit-identical to upstream except the MMQ crossover (a different kernel for 4..8 tokens).

Upstreamability gaps: closest to upstreamable of all series. Upstream tunes crossovers in tables, not env switches
(`get_mmvq_mmid_max_batch` per architecture, e.g. #34209 for RDNA2), so the Q8_0 crossover would become a table row
and the J=16 choice a config entry, each with numbers on more than gfx1151 (RDNA3.0, RDNA4). The Q8_1 cache touches
every backend context and the graph loop; upstream would ask for NVIDIA numbers, a review of the invalidation rules
(stream, views, fused chains) and no switch. Since #34122 upstream's fused `RMS_NORM` x weight writes the Q8_1 rows
for the products that read it (a scratch tensor reserved in `graph_optimize`), which is the cache's main case done
without a quantization kernel at all; the cache was then only asked when that lookup missed, and it was removed on
2026-12-16 (series 21) when it turned out to save nothing measurable on top. What it still
saves on top of that is the first thing to measure before keeping it. The mask-pointer
line is a compiler workaround and needs the ISA evidence in the PR.

## 4. Inkling 2 fusions and glue kernels

- `CUDA: inkling2: GGML_CUDA_INKLING2_FUSION=0 turns off the Inkling 2 fusions` (default on)
- `CUDA: inkling2: LDS-tiled relative-position bias kernel` (no switch)
- `CUDA: inkling2: LDS-tiled f32 GEMM for small f32 matmuls (GGML_CUDA_INKLING_F32_GEMM, default off)`

Tests: upstream's `REL_BIAS` cases, the f32 `MUL_MAT` cases of series 1. The tiled rel-bias kernel is bit-identical to
`rel_bias_f32`; F32_GEMM is not (KL 0.0008, MoE router excluded).

Upstreamability gaps: the tiled kernel replaces upstream's own `rel_bias_f32` (left in place, unused, so the file
keeps upstream's text), so it is a straight kernel improvement for upstream's fusion: it needs a comparison against
upstream's kernel (only the fork's former kernel was measured) and NVIDIA numbers. F32_GEMM is a generic f32 GEMM taken before BLAS for 32..4096 columns: upstream would
ask why hipBLAS is slow at these shapes (a BLAS config issue may be the real fix), NVIDIA/cuBLAS comparisons, and
would not accept a model name in a generic matmul path.

## 5. Inkling 2 decode and verify attention

- `CUDA: fattn-vec: read K/V once per K/V head for single-query GQA decode with an indexed bias`
  (`GGML_CUDA_FATTN_VEC_GQA`, default off)
- `HIP: fattn: Inkling 2 decode attention for a q8_0/q4_0 cache on RDNA3` (`GGML_CUDA_FATTN_INKLING`, default on;
  `_MIN_KV` 65536)
- `HIP: fattn: Inkling 2 small-batch (2..16 queries) attention on RDNA3` (`GGML_CUDA_FATTN_INKLING_SMALL`, default
  on; `_SMALL_MIN_KV` 32768; `GGML_CUDA_FATTN_INKLING_DEBUG`)
- `HIP: fattn: Inkling 2 small-batch kernel at short contexts (GGML_CUDA_FATTN_INKLING_SMALL_SHORT, default off)`

Tests: test-flash-attn-indexed-bias (decode and verify shapes in the cache layout), the 24/8-head
`FLASH_ATTN_EXT` eval cases (65536 and 32768 keys). Not bit-identical to the tile/vec kernels (different split and
accumulation); KL in the commit messages.

Upstreamability gaps: the kernels are hard-wired to one model (D=128, 24 query heads over 8 K/V heads, an indexed
bias, q8_0/q4_0, the `[pos][head]` cache layout) and named after it; upstream would want a GQA-aware WMMA decode
kernel for any head ratio inside `fattn-wmma`/`fattn-mma`, selected by `ggml_cuda_get_best_fattn_kernel` rather
than by an early return in `ggml_cuda_flash_attn_ext`, with no env switches or thresholds in env, and NVIDIA (MMA)
parity or a clear HIP-only scope. The vec GQA variant is generic CUDA code that was never run on NVIDIA and measured slower than the plain
vec kernel on gfx1151, hence off by default; it is the first candidate for removal.

## 6. Inkling 2 prefill attention

- `HIP: fattn: Inkling 2 WMMA prefill attention with the indexed bias on RDNA3` (`GGML_CUDA_FATTN_INKLING_PREFILL`,
  default on; `_BAND_MAX_KV` 16384)
- `HIP: fattn-inkling-prefill: split count by workgroup passes for long KV (GGML_CUDA_FATTN_INKLING_PREFILL_GRID=2, default off)`
- `HIP: fattn-inkling-prefill: second kernel for 128-query tiles with the K/V loads under the WMMAs` (no switch)
- `HIP: fattn-inkling-prefill: head-major K/V conversion and a per-evaluation flags cache (default off)`
  (`_PREFILL_V3=1|2`, `_PREFILL_FLAGS_CACHE`)

Tests: test-flash-attn-indexed-bias (prefill shapes, `TEST_INDEXED_BIAS_REPLAY` for the flags cache), the 64/128-query
eval cases, the 512/1024-query perf cases. GRID=2, the 128-query kernel, V3 and FLAGS_CACHE are bit-identical to the
first kernel.

Upstreamability gaps: as series 5, plus: one file of about 950 lines with two kernels and three switches;
upstream would take one kernel. The flags cache adds per-evaluation state to the backend context
that captured graphs depend on, which needs a design review. Upstream's rocWMMA/MMA prefill path on RDNA is the
thing to compare against at every rebase: when it catches up, this series goes. 2026-12-14: upstream's tile kernel
reads q8_0/q4_0 K/V in place (#31234), which halves the distance to `GGML_CUDA_FATTN_INKLING_SMALL_SHORT` of series 5
(1.4-1.9x per call left); the prefill and one-query paths are not affected.

## 7. MoE and dense matmuls on RDNA 3.5

- `HIP: mmq: IQ4_NL MUL_MAT_ID WMMA kernel for the MoE prefill on RDNA3.5` (`GGML_CUDA_INKLING_MOE`, default on;
  `_MOE_DEBUG`)
- `HIP: mmq: dense Q8_0 WMMA matmul on RDNA3.5 (GGML_CUDA_INKLING_Q8_DENSE, default off)`

Tests: the IQ4_NL `MUL_MAT_ID` and dense q8_0 `MUL_MAT` cases of series 1. The MoE kernel keeps MMQ's numerics (max
diff 2e-5); Q8_DENSE does not (KL ~0.004).

Upstreamability gaps: not model-specific in function (any IQ4_NL expert matmul with 128-multiple shapes, any dense
q8_0), but named after the model and outside the MMQ template system. Upstream would want them as RDNA3.5 configs or
a WMMA load-tile path inside `mmq.cuh` for IQ4_NL and Q8_0 (where `ggml_cuda_mmq_get_config` already lives), other
types and RDNA4 considered, and no switches.

## 8. KV cache

- `kv-cache : fast relative-position index fill` (no switch)

Tests: test-rel-pos-fill (CPU, compares with the original loop).

Upstreamability gaps: the relative-position fill is a host-side speedup of upstream's own `set_input_relative_pos`
and bit-identical; it replaces upstream's loop. With threads from the existing threadpool rather than `std::thread`
it is a reasonable upstream change.

## 9. Speculative decoding

- `speculative : dspark : greedy chain without in-graph draws (LLAMA_DSPARK_GREEDY_CHAIN, default off)`
- `speculative : dspark : --spec-draft-p-min on the top token without a confidence head` (no switch)
- `speculative : n-gram + draft model on hybrid targets: rollback states, ring size, cap heuristics`
  (`LLAMA_SPEC_NGRAM_RS`, `LLAMA_SPEC_HYB_NG_CAP`, `_NG_GROW`, `_DM_ADAPT`, all off)
- `speculative : session-wide suffix drafter (--spec-type suffix)` (`LLAMA_SPEC_SUFFIX` parameters)

Tests: test-suffix-draft (CPU). The rest has none.

Upstreamability gaps: the p-min fallback and the DSpark ring-size fix are bug fixes upstream would take with a
regression test. Everything else is configured through environment variables, which upstream does not do: they
would become `common_params_speculative` fields and CLI flags (`--spec-ngram-rs`, a suffix parameter string), with
`--help` text and docs/speculative.md. The suffix drafter needs a server test and acceptance numbers on public data.

## 10. Server context checkpoints

- `server : cheaper context checkpoints on short follow-up turns (default off)` (`LLAMA_SERVER_CKPT_KEEP_RESTORED=1|2`,
  `_MERGE_NEAR=N`, `_BUF_POOL=1`, `LLAMA_SERVER_PASS_TIMING=1|2`)

Tests: none.

Upstreamability gaps: needs server tests (tools/server/tests) for restore/keep/merge, CLI options instead of env, and
the timing logs dropped or moved to the existing slot timings. KEEP_RESTORED and BUF_POOL are output-identical and
the easiest to argue for.

## 11. K/V row lists on AMD (qwen4exp QSA)

- `HIP: fattn: K/V row lists on AMD WMMA` (`GGML_CUDA_FATTN_ROWS_WMMA=0..3`, default 1)
- `llama : probe K/V row list attention with several queries per list`
- `HIP: fattn-tile: single-query K/V row lists on AMD, skip the mask scan for short lists` (`GGML_CUDA_FATTN_ROWS_WMMA=4`)
- `qwen4exp : keep the dense mask for decode on a small cache (LLAMA_KV_ROWS_DECODE_MIN_KV)` (default 8192)

Tests: the QSA `FLASH_ATTN_EXT` cases of series 1 (`-p 'n_cells='`). FORK-QSA.md has the details.

Upstreamability gaps: the closest to an upstream PR of the feature series: it extends upstream's own kv_rows op
(#33007) to HIP. Upstream would want the mode switch gone (one selection), the decode threshold as a backend
property or measured per device rather than an env default tuned on gfx1151, the multi-query probe discussed with the
qwen4exp authors, and RDNA3.0/RDNA4 results.

## 12. Docs, 13. kernel-research

FORK.md, FORK-QSA.md and this file; then `kernel-research/` (standalone HIP prototypes, harnesses, burst scripts and
notes), one commit, not built by CMake. It belongs out of tree (its own repository): nothing in
the code series refers to it except comments that cite its notes.

## Differences from main-integrate-20261210

`git diff main-integrate-20261210 upstream-shape-20261210`:

1. `ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-vec.cuh`, `.gitignore`: the vec-kernel tuning hooks are removed
   (`#include "fattn-tune.h"` under `__has_include`, `GGML_FATTN_VEC_KQ_Q_THREADS`, `GGML_FATTN_VEC_V_Q_ROWS`, the
   `ggml_cuda_load_kv_a2` helper used only with `GGML_FATTN_VEC_UNALIGNED`). No such header exists and no build
   defines the macros, so the compiled code is the same.
2. Switches (owner decision, 2026-12-10), each applied in the commit of its series:
   - removed with their code: `GGML_CUDA_FATTN_INKLING_PREFILL_GRID=1` and `_PREFILL_QT` / `_PREFILL_SPLITS`,
     `GGML_CUDA_FATTN_INKLING_PREFILL_Q8` (the `Q8` template of `fp_attn` and `fp_q8_ld8`), `LLAMA_INKLING_KV_ROT`
     (the whole model commit), `GGML_CUDA_MMQ_J_MAX`, the router mode `GGML_CUDA_INKLING_F32_GEMM=1` (any non-zero
     value now means `2`);
   - default flipped to off: `GGML_CUDA_FATTN_VEC_GQA`;
   - made unconditional (the switch is gone): `GGML_CUDA_INKLING2_TABLE_TILED`, `GGML_CUDA_FATTN_INKLING_PREFILL_V2`
     (128-query tiles always take `fp_attn2`, `fp_attn<128>` is no longer instantiated), `LLAMA_INKLING_REL_POS_FAST`
     (on min(8, cores) threads; upstream's loop is replaced).
   With the live env (which set the unconditional ones to 1 and `VEC_GQA=0`) the outputs are unchanged; with the
   default env they are those of the live env's settings for these switches.
3. `FORK.md`: duplicate table rows listed once, the series layout, the switch changes above.
4. `PATCHSERIES.md`: this file.

Not done: a clang-format pass over the fork's lines (clang-format is not installed on the build machine). Whitespace
was checked by hand: no trailing blanks or tabs in the code series.

## Proposals

Done (2026-12-10): the dead experiments listed above are removed, `GGML_CUDA_FATTN_VEC_GQA` defaults to off,
and `TABLE_TILED`, `PREFILL_V2`, `REL_POS_FAST` are unconditional.

Still open:

- not bit-identical, would change default outputs: `GGML_CUDA_INKLING_F32_GEMM=2`, `GGML_CUDA_INKLING_Q8_DENSE=1`,
  `GGML_CUDA_FATTN_INKLING_SMALL_SHORT=1` (then `GGML_CUDA_FATTN_INKLING_SMALL_MIN_KV` loses its meaning).
- drafting defaults: `LLAMA_DSPARK_GREEDY_CHAIN=1`, `LLAMA_SPEC_NGRAM_RS=1` (would become CLI flags rather than
  defaults).
- `GGML_CUDA_FATTN_VEC_GQA`: now off by default; remove the variant if nobody turns it on.
- `GGML_CUDA_INKLING2_FUSION` (default on): only a measurement switch; could go once nobody A/Bs upstream's fusions.
- `GGML_CUDA_FATTN_INKLING_PREFILL_V3` and `_FLAGS_CACHE` (bit-identical, a few % only when the GPU is not
  power-limited, not in the live env) either become defaults after a measurement or go; the server checkpoint switches
  are not in the live env either. Naming: the switches mix `GGML_CUDA_INKLING_` and `GGML_CUDA_INKLING2_` prefixes;
  renaming them would break the live env, so it is left for whenever switches are removed anyway.

## Verification of this layout (2026-12-10)

Logs are kept outside the repository. Two passes: the reshaped series before the switch changes, then the tree
of this layout.

- Builds (HIP, gfx1151, the FORK.md configuration): the tip and the last commit of every code series (1, 6, 10, 14,
  17, 21, 25, 27, 28, 32, 33, 37) build. Warnings in fork code: a missing initializer for `common_speculative::hyb`
  (speculative.cpp) and the deprecated `ggml_flash_attn_ext_add_sinks` / `_add_indexed_bias` calls in
  test-flash-attn-indexed-bias.
- test-backend-ops -b ROCm0, default env and the live Inkling env: FLASH_ATTN_EXT 4661/4661, MUL_MAT_ID 1528/1528,
  MUL_MAT 2903/2903, REL_BIAS 9/9 (MUL_MAT_VEC_SHARED 12/12 in the first pass). test-flash-attn-indexed-bias passes in
  both envs and with `TEST_INDEXED_BIAS_REPLAY=3 GGML_CUDA_FATTN_INKLING_PREFILL_V3=2
  GGML_CUDA_FATTN_INKLING_PREFILL_FLAGS_CACHE=1`; test-rel-pos-fill 576/576 bit-identical; test-suffix-draft passes.
- Logits, Inkling 2 Mini IQ4_NL (q8_0 KV, wikitext, c 512, 100 chunks), base main-integrate-20261210 with the live
  env: this tree with the live env, and this tree with the default env plus only the live switches that still exist,
  both give PPL(Q) 7.099712, mean KLD 0.000000, max KLD 6.5e-5, same top 99.992%, the same as main-integrate against
  itself (that floor is the precision of the stored base logits): the logits are identical.
- Qwen4 35B-A3B Q8_0 (lazy mode, code text, c 16384, 4 chunks): identical to main-integrate in the first pass. The
  switch changes touch Inkling-only code (indexed-bias attention, the rel-bias op, the relative-position input, the
  Inkling graph) and a no-op default (`GGML_CUDA_MMQ_J_MAX`); the second Qwen4 run could not load next to the live
  server (GTT gate).
- llama-bench, one round, Inkling live env, q8_0 KV, d32768: pp512 728 against 726, tg128 30.56 against 30.53 tok/s.
  First pass: Qwen4 pp512 @ d65536 743 against 716, tg128 33.34 against 33.45.

## 14. qwen4exp prompt batches on RDNA 3.5

Added on top of the reshaped series on 2026-12-11.

- `CUDA: ssm-conv: fused conv state of recurrent layers for prompt batches` (`GGML_CUDA_SSM_CONV_STATE_LONG`, default on, bit-identical)
- `CUDA: MoE weighted reduction: launch the blocks in memory order` (no switch, same arithmetic)
- `CUDA: dsv4 hc pre/post: index the rows through a 2-D grid` (no switch, same arithmetic)
- `CUDA: conv-2d-dw: depthwise conv with a bf16 kernel` (`GGML_CUDA_CONV_2D_DW_BF16`, default on; summation order differs from im2col + mul_mat)
- `HIP: mmf: bf16 WMMA matmul for few rows of a long K` (`GGML_CUDA_BF16_WMMA`, default off)
- `tests : test-backend-ops: qwen4exp prompt-batch shapes`
- `docs : qwen4exp prompt batches on RDNA3.5: notes and FORK.md switches`

Qwen4-35B-A3B Q8_0, real text, 512-token batches: about +11% prompt throughput with the defaults, about +24% with
`GGML_CUDA_INKLING_Q8_DENSE=1` and `GGML_CUDA_BF16_WMMA=2`; mean KLD at the model's arithmetic floor (~0.008).
Notes: `kernel-research/qwen4-prefill/NOTES.md`.

Upstreamability gaps: the conv-state and MoE-reduction changes are generic and the closest to upstreamable (they need
NVIDIA numbers); the bf16 depthwise conv needs Vulkan/Metal parity or a fallback note; `GGML_CUDA_BF16_WMMA` is an
RDNA 3.5 tuning switch and would have to become a table entry in the matmul selection.

## 15. Analysis tools

Added on 2026-12-11 from old experiment branches (inkling-routing, inkling-tree).

- `speculative : dspark : draft top-3 and verify log (LLAMA_DSPARK_TOPK_LOG, default off)`
- `examples : llama-routing-dump: MoE top-k expert ids and weights per layer visit`

`LLAMA_DSPARK_TOPK_LOG=<path>` appends one line per DSpark draft (`D <pos>`, then the top-3 `id:p` of each drafted
position, from the host logits, so the draft's backend sampling is off while it is set) and one per server verify
(`V <n_accepted> <n_draft> <target token>`): the data for bounding what tree speculation would gain.
`llama-routing-dump` is a separate binary: `ROUTING_DUMP=<file> llama-routing-dump -m <model> -f <prompt> -n <tokens>`
writes the router's top-k ids and weights of every layer visit (each pass of a looped core separately), prefill
and greedy decode, as int32 records `{phase, il, kind, k, n_tokens}` + values. `ROUTING_WNAME` picks the weights tensor
(default `ffn_moe_weights_norm`).

Tests: none (logging only; both exercised once on Inkling 2 Mini when added).

Upstreamability gaps: out of tree for good. The top-k log is an environment-variable file log in `common/` and the
server; upstream would want it in the speculative stats or a debug flag. The routing dump would fit as an
`eval-callback`-style example only with a documented output format and a reader script.

## 16. get_rows for many short rows

Added on 2026-12-11 from the branch qsa-rocm-getrows-exp.

- `tests : test-backend-ops: GET_ROWS with many short rows`
- `CUDA: get_rows: several short rows per block (GGML_CUDA_GET_ROWS_SHORT, default off)`

Tests: `-o GET_ROWS` (with and without the switch), `perf -o GET_ROWS` for the 128-value cases. A copy, so
bit-identical. 1.3-1.8x faster at 4096..32768 rows of 128 values in the op benchmark; the gain per decode step in
qwen4exp (one gather of n_kv/4 pooled keys per QSA layer, FORK-QSA.md "Limits") is not measured yet, hence off.

Upstreamability gaps: generic and small; upstream would want it without a switch, chosen by row length and count,
with NVIDIA numbers and a look at the quantized paths (only float sources take it).

## 17. kernel-research notes and docs

- `kernel-research : Inkling 2 DSpark draft head: the reference forward` (`kernel-research/dspark-inkling/NOTES.md`)
- `docs : PATCHSERIES.md and FORK.md for series 15-17`

The fork's own port of the Inkling 2 DSpark head (a dflash backbone written before upstream's #32218) is not carried:
upstream's converter and graph are what the fork drafts with. Only its analysis of the reference forward is kept.

## 18. LoRA adapters

Added on 2026-12-12. A rank-32 attention adapter on Inkling 2 Mini (7 matrices x 24 layers, each evaluated twice by the
loop) cost 1344 extra dispatches per decoded token: 14% of the decode speed, 12-18% of a 4- or 8-token verify batch.

- `llama-bench : attach a LoRA adapter from the environment (LLAMA_BENCH_LORA, LLAMA_BENCH_LORA_SCALE)`
- `llama : lora: no SCALE node for a delta whose scale is 1 (LLAMA_LORA_UNIT_SCALE_SKIP, default on)`
- `tests : test-backend-ops: matrix multiplication with a LoRA delta`
- `llama : lora: one matmul for the lora_a of weights that share an input (LLAMA_LORA_CAT_A)`
- `llama : lora: merged copies of the adapted weights (LLAMA_LORA_MERGE, default off)`
- `server : --lora-init-without-apply starts the adapters at scale 0`
- `server : keep the prompt cache across a change of the LoRA scales (LLAMA_SERVER_LORA_KEEP_CACHE, default off)`
- `docs : PATCHSERIES.md and FORK.md for series 18`

What each does:

- Without the SCALE node the delta of a single token is `MUL_MAT(A, x)` and `MUL_MAT(B, .) + ADD`, which upstream's
  mat-vec + bias fusion takes as one kernel: 672 extra dispatches per token instead of 1344. Same values.
- `LLAMA_LORA_CAT_A` stacks, when the adapter is loaded, the `lora_a` of the weights of a layer that the graph gives the
  same input (default: Inkling 2's query-side group `attn_q,attn_rel,attn_sink_proj,attn_gate`; `0` = off; or a comma
  list of names for other models). A single-token graph computes the stacked product once and the `lora_b` matmuls
  read views of it: 528 dispatches. The graph shares the product only between weights that are given the same input
  tensor, so a wrong list costs time, not correctness. Batches keep the separate matmuls (the views of a batch are not
  contiguous and the copies cost more than the matmuls). Same values.
- `LLAMA_LORA_MERGE=f32|f16|q8_0` makes, when the adapter is loaded, a copy of every adapted matrix with the delta
  added. A graph in which that adapter is the only one on the weight, at scale 1, multiplies with the copy and adds
  nothing: the graph of the base model, with all of its fusions. Other scales and adapter mixes use the deltas as
  before, scale 0 the base weights. `q8_0` (Q8_0 weights only) keeps each block's scale and rounds stochastically
  with a fixed seed, because the delta of a fine-tune is mostly below the Q8_0 step of a weight that already sits on
  the grid, and rounding to nearest returns the base weight (measured: the perplexity of the base model). `f16` and
  `f32` hold the sum itself, but a float matrix is 2-4x the bytes of the Q8_0 one per decoded token.
- `--lora-init-without-apply` did not do what its documentation says in llama-server: a request without a `lora`
  field takes the scales of the loaded list, which stayed 1. The server now sets them to 0 when the flag is given.
- `LLAMA_SERVER_LORA_KEEP_CACHE=1` makes `lora_should_clear_cache` always answer no, so the slot's tokens, the context
  checkpoints and the host prompt cache survive a change of the adapter scales, in both directions (upstream keeps
  them only for an aLoRA, whose adapter is trained for a base-model prefix). The reused part of the context is then
  not what the new scales would have computed. An experiment switch.

An adapter at scale 0 was already free: `llama_context::set_adapters_lora` never puts it in the graph's list.

Measured on gfx1151, Inkling-2-Mini IQ4_NL-B + a rank-32 adapter on its 168 Q8_0 attention matrices, q8_0 KV,
llama-bench, two rounds (t/s; base / adapter before / no SCALE / + stacked lora_a / merged f16 / merged q8_0):

| shape | base | adapter at scale 0 | before | no SCALE | + stacked lora_a | merged f16 | merged q8_0 |
|---|---|---|---|---|---|---|---|
| tg128 | 36.1 | 36.2 | 31.1 | 32.7 | 33.2 | 28.8 | 35.9 |
| tg128 @ d32768 | 30.3 | 30.3 | 26.2 | 27.8 | 28.2 | 24.0 | 30.2 |
| pp4 @ d16384 | 80 | 81 | 66 | 68 | 68 | 71 | 77 |
| pp8 @ d16384 | 129 | 129 | 113 | 118 | 116 | 120 | 127 |

The pp rows are means of three 4- or 8-token batches with a standard deviation of about 10 t/s. tg128 has two modes
per process about 5% apart (36.1 and 34.2 for the base model); the table has the fast mode of each arm.

Logits (wikitext, 100 x 512): no SCALE and the stacked lora_a give the perplexity of the unchanged code to the last
printed digit, also through llama-server for single tokens (160 tokens, top-10 logprobs bit-identical). An adapter at
scale 0 gives the logits of the model without it. Merged copies against the unmerged adapter: mean KLD 0.0031 (f32),
0.0033 (f16), 0.0032 (q8_0, stochastic), where the model without the adapter is at 0.0045 and Inkling 2's logits move
by 0.003-0.005 under any change of the arithmetic (its MoE routing is discontinuous); on the CPU backend q8_0 and f32
are 0.0022 and 0.0021 against 0.0038 without the adapter. Teacher-forced over 256 generated tokens of 10 prompts
(llama-server, top-40 logprobs), the q8_0 copies are at 0.0036 from the unmerged adapter, a change of `-ub` at 0.0034 and
the model without the adapter at 0.018. Free-running greedy generations still diverge after some tens of tokens, as
they do for any change of the arithmetic. The merged f32 copy reproduces `W x + B (A x)` on a random
vector to 5e-4 of the delta. A MoE-expert adapter (Qwen4-35B-A3B, `MUL_MAT_ID`) is untouched by the stacking and the
merge and keeps its logits.

Tests: `test-backend-ops -o LORA_DELTA` (the delta graph with and without SCALE, and through a view of a stacked
product). No test of the load-time code.

A fused kernel for the whole delta (`A x`, `B .`, scale, add in one launch, one or several blocks per token) was
written and dropped: 36-40 us per launch against 4 + 2 us for the two mat-vec kernels, because the `A x` part then
runs inside one compute unit per block.

Upstreamability gaps: the SCALE skip is two lines and upstreamable. The stacked lora_a needs a way to know which
weights share an input that is not a per-architecture name list, and is worth little where dispatches are cheap. The
merged copies duplicate what `llama-export-lora` does offline; upstream would want them as an explicit API
(`llama_adapter_lora_merge`) with the memory cost reported, and the stochastic Q8_0 rounding would need a case of its
own. The `--lora-init-without-apply` fix is a plain bug fix for upstream. `LLAMA_SERVER_LORA_KEEP_CACHE` is an
experiment switch and stays out of tree.

## 19. Dense Q8_0 prompt matmuls on the fp16 WMMA

Added on top on 2026-12-14.

- `tests : test-backend-ops: MUL_MAT cases at Nanbeige4.3-3B shapes`
- `HIP: mmq: dense Q8_0 matmul through the fp16 WMMA on RDNA3.5 (GGML_CUDA_Q8_F16_WMMA, default off)`
- `HIP: mmq: fp16 WMMA matmul: residual add and SwiGLU in the store (GGML_CUDA_Q8_F16_WMMA_FUSE, default on)`
- `docs : Nanbeige4.3-3B prompt batches: notes, FORK.md and PATCHSERIES.md for series 19`

Prompt batches of a dense Q8_0 model: MMQ runs their matmuls at 11-13 TFLOPS on gfx1151 with 8-bit activations. The new
path (`mmq-f16-wmma.cu`) rounds the activations to fp16 once per call, stages the q8_0 weights as fp16 with their block
scale and accumulates in f32 on the fp16 WMMA, 256 rows x up to 128 columns per workgroup (17-20 TFLOPS). The second
commit lets that kernel write the residual add or the SwiGLU that follows the matmul (one matcher in `fusion.cu`, taken
before the other fusions and only when the matmul path takes the call).

Nanbeige4.3-3B Q8_0, llama-bench, two interleaved rounds: pp331 725 / 670 -> 998 / 1004 t/s, pp512 838 -> 1171 / 1148,
pp2048 764 / 765 -> 1002 / 1005, tg128 28.4 in every run (the path needs 48 columns). Through llama-server with
classification-shaped requests (~331 prompt tokens, one output token): 660 -> 920-935 t/s with one slot.

Logits: not bit-identical to MMQ. Against the same matmuls with f32 activations (`GGML_CUDA_Q8_F16_WMMA_REF=1`) the mean
KLD is 0.0008 on wikitext (8 x 512) and 0.0001 on code (1 x 4096) where MMQ has 0.0037 and 0.0095; against the MMQ build
it is 0.0067 / 0.022, which is MMQ's own activation noise. The fused store does not change the logits. With the switch
unset the logits of the base build are reproduced (mean KLD 0, the resolution of the logit file).

Tests: `test-backend-ops -o MUL_MAT` (2941 cases with the switch on and off, the Nanbeige shapes among them),
`-o FFN_BLOCK` (the fused chains, switch on, off and with `GGML_CUDA_Q8_F16_WMMA_FUSE=0`). Notes with the profile, the
ablations and what did not pay: `kernel-research/nanbeige-prefill/NOTES.md`.

Upstreamability gaps: a generic idea (fp16 activations instead of Q8_1 for prompt batches of Q8_0 weights) with an
RDNA 3.5-only kernel. Upstream would want it inside the MMQ configuration (a per-architecture choice of the activation
format, as Blackwell's FP4 path has), other weight types, numbers on RDNA 3.0/4 and NVIDIA, the reference kernel as a
test rather than a switch, and the epilogues expressed through the existing `ggml_cuda_mm_fusion_args` instead of a
second matcher. It overlaps `GGML_CUDA_INKLING_Q8_DENSE` (series 7), which it beats on every shape measured from 48
columns; one of the two should go.

## 20. MiniCPM5-15B-A2.5B

Added on top on 2026-12-15 (after the docs commit of the rebase onto 0da2b846c).

- `tests : test-backend-ops: MiniCPM5-15B-A2.5B shapes, a causal mask for the attention cases`
- `CUDA: topk-moe: 160 experts (GGML_CUDA_TOPK_MOE_160, default off)`
- `CUDA: MoE weighted reduction: up to 32 used experts (GGML_CUDA_MOE_REDUCE_WIDE, default off)`
- `HIP: fattn: attention over several queries for 4, 8 or 16 query heads per K/V head on the fp16 WMMA (GGML_CUDA_FATTN_GQA_WMMA, default off)`
- `HIP: mmq: Q8_0 MUL_MAT_ID through the fp16 WMMA on RDNA3.5 (GGML_CUDA_Q8_F16_WMMA_ID, default off)`
- `server : no new drafts while several slots generate (LLAMA_SERVER_SPEC_MAX_SLOTS, default off)`
- `docs : MiniCPM5-15B-A2.5B: notes, FORK.md and PATCHSERIES.md for series 20`
- `CUDA: topk-moe, MoE reduce: 160 experts and up to 32 used experts on by default` (added after the docs commit)

A MoE model with 160 experts of 512, 16 used per token, and 32 query heads over 2 K/V heads. Two of upstream's
fusions stop just short of it: the fused router top-k has no instance for 160 experts and the fused weighted sum of
the expert outputs ends at 15 experts (the 31-node limit of `ggml_can_fuse_subgraph`). Both are extended behind
switches, because the fused kernels are not bit-identical to the separate ops and on this model any last-bit change
of a router weight moves the logits by the ubatch-size floor. The attention kernel (`fattn-gqa-wmma.cu`) is new: the
generic WMMA kernel serves 8 queries x 8 heads per pass over the keys, this one 256 query rows, with the tile loop
of the Inkling 2 prefill kernel and a mask flag per (16 queries, 64 keys). The expert kernel is series 19's dense
kernel with the columns read through the list sorted by expert. The server switch stops drafting while more than N
slots generate.

MiniCPM5-15B-A2.5B Q8_0 on gfx1151, llama-bench, medians of 5 repetitions over three interleaved rounds (the base
build measured twice per round): pp512 1380-1590 -> 1754-1866 t/s, pp2048 1260-1348 -> 1806-1834, tg128 59.1-62.3 ->
64.2-64.8; with `-ub 2048` pp2048 1370-1533 -> 2277-2296. At 16384 tokens of depth (two rounds): pp512 529-542 ->
1119-1129, pp2048 504-515 -> 1081-1082, tg128 53.3-53.6 -> 55.2-55.3. Of the pp2048 gain the fusions give 6%, the
attention kernel 11%, series 19's dense switch 6% and the expert kernel 8% (18% with 2048-token ubatches). Q4_K_M
with the fusions and the attention kernel: pp2048 1399-1495 -> 1774-1805, tg128 83.5-87.8 -> 92.6-92.8, pp512 at depth
16384 556-564 -> 1051-1098. The new build with every switch unset runs at the base build's speed (pp2048 1271-1351,
tg128 59.1-62.4 in the same rounds). llama-server: decode 56.8-57.9 -> 59.6-60.1 t/s, classification-shaped requests
(317 prompt tokens) 1161-1167 -> 1340-1426 t/s. With a DSpark draft and 8 slots generating, the aggregate decode is
104 t/s, 146 with `LLAMA_SERVER_SPEC_MAX_SLOTS=1`, 147 without a draft.

Logits against the base build (mean KLD; the floor is a 256-token ubatch against the 512-token one on the base build):
Q8_0 wikitext 100 x 512 and code 8 x 4096: floor 0.0040 / 0.0042, the two fusions 0.0040 / 0.0036, with the attention
kernel 0.0047 / 0.0052, every switch 0.0051 / 0.0052 (same top token 96.6% / 97.4% against 96.8% at the floor).
Q4_K_M: floor 0.0053 / 0.0056, fusions and attention 0.0046 / 0.0059. With every switch unset the logits of the base
build are reproduced (mean KLD 0, the resolution of the logit file), also for Inkling 2 Mini IQ4_NL with its server's
switches and Nanbeige4.3-3B Q8_0 with `GGML_CUDA_Q8_F16_WMMA=1`.

Tests: `test-backend-ops -o TOPK_MOE` (697), `-o MOE_REDUCE` (14), `-o MUL_MAT_ID` (1603), `-o FLASH_ATTN_EXT` (4796, also
with `FA_CAUSAL_MASK=1` and a forced split count), `-o MUL_MAT` (2960) and `-o FFN_BLOCK` (7), each with its switch on
and off. Notes with the profile, the floors and what did not pay: `kernel-research/minicpm5/NOTES.md`.

The last commit makes the two fusions the default: `GGML_CUDA_TOPK_MOE_160` and `GGML_CUDA_MOE_REDUCE_WIDE` are on
unless set to `0`, like the fork's other default-on switches. Only graphs with 160 experts, or with 16 to 32 used
experts, change path: the other expert counts and the sums of 2 to 15 experts were fused before and are not touched.
MiniCPM5-15B-A2.5B Q8_0 in the default environment against the default of the commit before: mean KLD 0.0040
(wikitext 100 x 512, same top token 96.8%) and 0.0036 (code 8 x 4096, 97.8%), where the 256-token ubatch floor is
0.0040 / 0.0042 (96.8% / 97.6%); the logits are those of the commit before with both switches at `1` (mean KLD 0,
maximum 6e-5, the resolution of the logit file), and with both at `0` those of its default (mean KLD 0, maximum 6e-5).
Tests: the full `test-backend-ops` run in the default environment (24096), `-o TOPK_MOE` (697) and `-o MOE_REDUCE` (14)
with the switches unset and at `0`; with `GGML_CUDA_OP_STATS=1` the 160-expert router case is 1 fused dispatch by
default and 8 ops at `0`.

Upstreamability gaps: the 160-expert instance and the `_ext` call in the reduction matcher are two-line changes for
upstream as they are (without the switches; upstream accepts the fused kernels' arithmetic for every other expert
count). The attention kernel is RDNA 3 only and overlaps upstream's WMMA kernel: upstream would want the wider query
tile as a configuration of `fattn-mma-f16.cuh` (more query columns per K/V pass for high GQA ratios), quantized
caches, sinks and the other head sizes. The expert kernel shares the gaps of series 19. The server switch is a
policy that upstream would rather derive from measured acceptance than from a slot count.

## 21. Housekeeping (2026-12-16)

- `docs : housekeeping: Q8_1 cache removed, Qwen4 rebase check, FORK.md and PATCHSERIES.md`

Until the rebase onto 18e1bd7e5 this series also held `CUDA: mmvq: remove the Q8_1 activation cache
(GGML_CUDA_MMVQ_Q8_CACHE)`, the reverse of what was the third commit of series 3 (`CUDA: mmvq: quantize activations
shared by consecutive products once`). Both were dropped at that rebase; the measurements that led to the removal: Inkling 2 Mini IQ4_NL (q8_0 cache, the server's switches), a decoded token: 1980 dispatches and 1.08 kernels per `MUL_MAT` with the cache on and off (2508 and 1.06 with a LoRA adapter on the attention), llama-bench tg128 over three interleaved rounds 36.06 / 36.14 / 35.93 t/s with it and 36.10 / 36.16 / 36.29 without, 32.35 / 32.99 / 33.05 against 31.75 / 33.02 / 33.02 at 16384 tokens of depth; llama-server with the DSpark draft, the same four prompts: the same tokens and accepted drafts, 31.8 against 31.4 t/s in the round without a cold start. Nanbeige4.3-3B Q8_0: 534 dispatches and 1.01 kernels per `MUL_MAT` either way. Qwen4-35B-A3B Q4_K_M is the one model measured where the cache still saved launches (1.46 against 1.51 kernels per `MUL_MAT`, 22 per token): tg128 41.62 / 41.24 t/s with it, 41.41 / 41.05 without and 41.27 / 41.40 on the tree without the cache code, at most 0.5% and inside the spread of the rounds. MiniCPM5-15B-A2.5B Q8_0: 532 dispatches and 1.01 kernels per `MUL_MAT` either way.
Tests: `test-backend-ops -o MUL_MAT_VEC_SHARED` 12/12, `-o MUL_MAT` 2960/2960 (also with the Inkling server's switches),
`-o MUL_MAT_ID` 1603/1603 on the tree without the cache.

Looked at and kept: `GGML_CUDA_INKLING_Q8_DENSE` (series 7). `GGML_CUDA_Q8_F16_WMMA` (series 19) beats it on dense Q8_0
models, but the Inkling 2 Mini server sets it and it is worth 3.5-4.5% of prompt throughput there (pp2048 at `-ub 1024`,
two interleaved rounds: 858, 859 -> 891, 890 t/s; 765, 766 -> 792, 802 at 16384 tokens of depth; with
`GGML_CUDA_Q8_F16_WMMA=1` instead 875, 889 and 747, 797, the first of each pair from a round whose control was 5% low).
It can go once that server runs the fp16 WMMA switch instead, which changes its logits and needs its own KLD check.

The Qwen4-35B-A3B check that the rebase left open is in FORK.md ("Housekeeping"): logits reproduced, speed within the
spread of the rounds.

## 22. NemoChonk Nano

Added on top on 2026-12-22, after the rebase onto 18e1bd7e5 (the first upstream base with the model).

- `tests : test-backend-ops: NemoChonk Nano shapes`
- `CUDA: mmf: f32 matmuls of at most 4 x 4 weights in one elementwise kernel (GGML_CUDA_F32_TINY, default off)`
- `docs : NemoChonk Nano: notes, rebase onto 18e1bd7e5, FORK.md and PATCHSERIES.md`

The kernel is a new file (`mmf-tiny.cu`) and one early exit in `ggml_cuda_mul_mat` (`mm.cu`), after the bf16 WMMA
one. It takes 2-D contiguous f32 operands with K <= 4 and at most 4 rows, any number of columns.

Tests: `-o MUL_MAT` 3115/3115 with the switch, the cases with m, k in {1, 3} x {1, 3}, 4 x 4, 2 x 4 and 1 x 1 at 1, 257,
3072 and 21504 columns reach it. NemoChonk Nano MXFP4-Q8_0: mean KLD 0 against the default path (wikitext 20 x 512),
pp2048 556 -> 610 t/s (532 on upstream), medians of four interleaved rounds.

Upstreamability gaps: upstream would rather fix the dispatch than add a kernel behind a switch: a `MUL_MAT` whose
weight matrix has one row of 3 values goes to the matrix-vector kernel with the operands swapped (one wave per
"row" of 3), and 3 x 3 goes to BLAS. A PR would make the tiny case a row of the dispatch table with numbers on
NVIDIA, and would have to say what the summation order is (it differs from both paths it replaces). A model-side
alternative is to build the stream mixes from `SCALE` / `ADD` or a dedicated op, as the DSV4 hyper-connections do.

## 23. Small-batch attention for grouped heads (Nanbeige4.3-3B)

Added on top on 2026-12-24.

- `HIP: fattn: attention over 1..16 queries for any number of query heads per K/V head (GGML_CUDA_FATTN_GQA_SMALL, default off)`
- `tests : test-backend-ops: decode and draft-verify attention batches of grouped heads (Nanbeige4.3-3B shapes)`
- `HIP: fattn: prompt batches on the grouped-head kernel (GGML_CUDA_FATTN_GQA_SMALL=2); reference kernel and operand dump`
- `docs : small-batch attention for grouped heads: notes, FORK.md and PATCHSERIES.md`

The kernel (`gq_small`) and its flag kernel are added to `fattn-gqa-wmma.cu` and share its helpers and its combine
kernel; `fattn.cu` gets one early exit in front of the 16+ query kernel and the measurement switches
`GGML_CUDA_FATTN_TRACE`, `GGML_CUDA_FATTN_DUMP` and (in `fattn-gqa-wmma.cu`) `GGML_CUDA_FATTN_REF`. With the switch unset the logits are those of the base (mean KLD 0, max 5.6e-5 against the
stored logits of the base build). Notes: `kernel-research/nanbeige-fa/NOTES.md`.

Tests: `-o FLASH_ATTN_EXT` 5270/5270 with the switch off, `=1` and `=2` (294 new cases). Nanbeige4.3-3B Q8_0, f16 K/V, three interleaved rounds: one attention call 0.69 -> 0.33 ms (1 query),
0.66 -> 0.33 ms (4), 1.60 -> 0.34 ms (8) at 16k keys and 1.64 -> 0.63, 1.35 -> 0.65, 3.32 -> 0.64 ms at 33k; a step
of 1 / 4 / 8 tokens 64.6 / 64.9 / 112.6 -> 50.9 / 53.2 / 58.0 ms at 16k and 106.4 / 95.9 / 190.8 -> 63.2 / 64.1 / 70.2 ms
at 32k. `=2` (prompt batches): pp512 1040 -> 1149 t/s at depth 0, 605 -> 905 at 4096, 258 -> 575 at 16384, 138 -> 390
at 32768 (medians of three rounds).

Accuracy: per call against a double-precision evaluation of operands dumped from the model, the kernel is 1.4e-4 to
7.5e-4 off (the rounding of the scaled Q to fp16), the generic kernels 4e-4 to 7e-3 at 1..8 queries and 8e-3 to 2e-2 at
512. In the model against the reference kernel (`GGML_CUDA_FATTN_REF=1`), 8 chunks at c8192: mean KLD 0.024 (code) and
0.027 (wikitext) for `=2`, where the generic prompt kernel has 0.042 and 0.046 and reads a PPL 1.5 to 3% below the
reference; batches of 8 are equal for both (0.026 to 0.030). `-o FLASH_ATTN_EXT` is 5270/5270 with `=1` and `=2`.

Upstreamability gaps: a second kernel beside the generic ones, RDNA 3 only, f16 K/V and head size 128 only, no
`kv_rows` (unified cache), no bias other than the mask; the split count is tuned on one GPU. Upstream's own lever
would be `ncols2` for ratios that are not powers of two in the generic kernels.

## Rebase onto 18e1bd7e5 (2026-12-22)

Series 0-20 are carried in order; of series 3 the Q8_1 activation cache is gone and of series 21 the commit that
removed it (they cancelled; `git diff` of the two trees shows no trace in `mmvq.cu`, `common-context.cuh` or
`ggml-cuda.cu`). What moved under the series:

- series 1, 3, 14, 16, 18, 19, 20 (every commit with test cases): `tests/test-backend-ops.cpp` is now one file per
  op group (#35075). The cases are registered from the file of their group (`--check-groups`).
- series 9 (`LLAMA_DSPARK_GREEDY_CHAIN`) and 15 (`LLAMA_DSPARK_TOPK_LOG`): upstream #34340 builds the greedy DSpark
  graph itself and reads the drafts from `h_nextn`. The first keeps its line in `common/speculative.cpp` and no
  longer touches `src/models/dspark.cpp`; the second keeps the logits of the draft rows when the log is on.
- series 11: the MMA kernel has upstream's indexed-bias parameter (#33180) next to `use_kv_rows`.
- series 14: the fused conv state sits next to upstream's BF16 `SSM_CONV` template (#34215).
- series 2, 6, 10, 11: adjacent insertions in `llama-context.cpp`, `server-context.cpp`, `common-context.cuh`.

Verification is in FORK.md ("Rebase onto 18e1bd7e5"): the full `test-backend-ops` run, every switch on and off, and
the logits of five models against the previous base. Only the tip was built.

## Rebase onto 0da2b846c (2026-12-14)

All 20 series are carried; none is dropped and the order is unchanged. What moved under them:

- matmul dispatch: `ggml_cuda_mul_mat` / `ggml_cuda_mul_mat_id` are in `mm.cu` (#34513). Series 2 (routing statistics),
  4 (`ggml_cuda_inkling_f32_gemm`), 14 (`ggml_cuda_mul_mat_bf16_wmma`) and 19 (`ggml_cuda_mul_mat_q8_f16_wmma`) hook in
  there; their early exits stay behind upstream's FWHT and padding checks and in front of the kernel selection.
- Inkling 2 fusion matchers: `ggml_cuda_try_fuse_inkling2` is in `inkling2.cu`, with the `GGML_CUDA_INKLING2_FUSION`
  check of series 4. Series 19's matcher is still called from `ggml_cuda_try_fuse` in `fusion.cu`.
- backend context: `common-context.cuh` (#34725) holds the Q8_1 cache (series 3) and the flags cache (series 6). New
  fork kernel files include `common-context.cuh` plus the split headers they use (`common-arch.cuh`, `common-math.cuh`,
  `common-reduce.cuh`), not `common.cuh`.
- result types: a matmul may write BF16 (#33024). Every fork matmul kernel checks for an F32 result before it takes
  a call.
- series 14: `moe_weighted_reduction` is upstream's template over the result type with the fork's grid; `dsv4_hc_pre`
  is upstream's kernel with the in-kernel weights (#34207) and the fork's grid.

Verification (logs are kept outside the repository):

- Builds (HIP, gfx1151, the FORK.md configuration): the tip and the last commit of every code series (commits 1, 6, 10,
  14, 17, 21, 25, 27, 28, 32, 33, 37, 45, 48, 50, 59, 63) build.
- test-backend-ops -b ROCm0, default env: 23967/23967 (all ops). With the Inkling server's switches
  (`GGML_CUDA_INKLING_F32_GEMM=2 GGML_CUDA_INKLING_Q8_DENSE=1 GGML_CUDA_FATTN_INKLING_SMALL_SHORT=1`): MUL_MAT
  2960/2960, MUL_MAT_ID 1586/1586, FLASH_ATTN_EXT 4692/4692, REL_BIAS 9/9. Each switch of the FORK.md table on and off
  on the ops it touches: MUL_MAT with `GGML_CUDA_Q8_F16_WMMA=1`, `GGML_CUDA_BF16_WMMA=1|2`, `GGML_CUDA_INKLING_Q8_DENSE=1`,
  `GGML_CUDA_INKLING_F32_GEMM=2`, `GGML_CUDA_MMVQ_Q8_CACHE=0` (2960/2960 each); FFN_BLOCK 7/7 with the fp16 WMMA on, off
  and with `_FUSE=0`; MUL_MAT_ID with `GGML_CUDA_MMID_Q8_MMQ_MIN=0` and `GGML_CUDA_INKLING_MOE=0` (1586/1586);
  MUL_MAT_VEC_SHARED 12/12 with the cache on and off; GET_ROWS 251/251 with and without `GGML_CUDA_GET_ROWS_SHORT`;
  SSM_CONV_STATE 20/20 with and without `_LONG`; CONV_2D_DW 19/19 (15/15 with `_BF16=0`, which leaves the bf16 cases
  unsupported); LORA_DELTA 32/32; the indexed-bias and 128-wide FLASH_ATTN_EXT cases (982) with the dedicated kernels
  off, with `GGML_CUDA_FATTN_VEC_GQA=1`, and with `_PREFILL_V3=1|2`, `_PREFILL_FLAGS_CACHE=1`, `_PREFILL_GRID=2`; the
  row-list cases with `GGML_CUDA_FATTN_ROWS_WMMA=1|2|4` (138/138) and `3` (55/55); upstream's SITU, L2_CLIP, REL_BIAS,
  DEPTH_MIX and LOOP_CTRL with `GGML_CUDA_INKLING2_FUSION` on and off (SHORT_CONV with it off aborts in upstream's
  unfused kernel, as before the rebase). test-flash-attn-indexed-bias passes in the default env, with the server's
  switches and with `TEST_INDEXED_BIAS_REPLAY=3` + V3 + flags cache; test-rel-pos-fill 576/576; test-suffix-draft passes.
- Logits against the previous base (fork commit `1b38fde9c` on `42db93ea2`): Nanbeige4.3-3B Q8_0, wikitext 100 x 512
  and code 8 x 4096, with `GGML_CUDA_Q8_F16_WMMA=1` and unset: mean KLD 0.000000, maximum 6e-5 (the resolution of the
  logit file), also with `GGML_CUDA_Q8_F16_WMMA_FUSE=0`. Inkling 2 Mini IQ4_NL, q8_0 cache, wikitext 100 x 512, the
  server's switches: mean KLD 0.000383, maximum 0.087, same top token 99.29%, PPL 7.0992 against 7.0997. The floor, a
  256-token ubatch against the 512-token one on the same build: 0.002299, maximum 0.33, same top token 98.0%; at 256
  tokens the two builds agree to the last printed digit.
- Speed, interleaved rounds on a GPU shared with other jobs (the absolute numbers are below those of FORK.md):
  Nanbeige4.3-3B Q8_0 llama-bench pp331 / pp512 / pp2048 with `GGML_CUDA_Q8_F16_WMMA=1`: 591, 521 / 563, 646 / 631, 628
  t/s before and 609, 570 / 769, 666 / 693, 608 after; unset: 430, 419 / 635, 543 / 507, 501 before and 430, 376 /
  552, 523 / 510, 491 after; tg128 between 17.7 and 21.6 for every arm over five runs each, with the same dispatches
  and kernels per token with the switch on and off. Op benchmark (`test-backend-ops perf`, MUL_MAT, MUL_MAT_ID,
  GET_ROWS, FFN_BLOCK, CONV_2D_DW, DSV4_HC_PRE/POST; 496 cases, two rounds): geometric mean of the time 0.987 of the
  previous base; the bf16 hyper-connection shapes that looked 15-20% slower there are equal in three more rounds.
- Attention, `test-backend-ops perf -o FLASH_ATTN_EXT` with `FA_PERF_INDEXED_BIAS=3`, q8_0 cache, us per call before ->
  after: 6 queries at 1280 / 8192 / 16384 / 24576 keys without `GGML_CUDA_FATTN_INKLING_SMALL_SHORT` 126-129 -> 120-129,
  830-832 -> 504-521, 1667-1697 -> 991-996, 2478-2492 -> 1523-1557 (upstream #31234); with it 80-84 -> 84-86,
  288 -> 298-311, 535-544 -> 524-551, 723-819 -> 791-820. 65536 keys, one query: 1348-1493 -> 1077-1266 with the
  dedicated kernel, 1629-1746 -> 1787-1812 without; four queries: 1119-1318 -> 1258-1301 with it, 6996-7006 ->
  3137-3198 without. The mask-pointer check of FORK.md (32768 keys, one query, q8_0): 657-682 us with the bias,
  682 without.
- Not measured at this rebase: llama-bench of Inkling 2 Mini and Qwen4-35B-A3B, and the Qwen4 logits (the machine
  had no room for them next to the models it was serving). Done on 2026-12-16 with the Q4_K_M file, see section 21.
