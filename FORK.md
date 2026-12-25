# llama.cpp for AMD Strix Halo (gfx1151, ROCm)

This is a personal fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), tuned for one machine class:
AMD Strix Halo (Radeon 8060S, `gfx1151`, RDNA 3.5) with the ROCm/HIP backend and unified memory. It is rebased on
upstream master from time to time. Everything not listed here is upstream's.

Current base: upstream `18e1bd7e5` (2026-12-20). The previous base was `0da2b846c` (2026-12-14); see "Rebase onto
18e1bd7e5" below for what changed.

**Read this first**

- The kernels and fusions added here were written by AI agents (Claude) under the direction of the fork's owner. They
  have **not** been reviewed by the llama.cpp maintainers.
- They are measured on gfx1151 only. Paths gated on RDNA 3 / RDNA 3.5 are untested on other RDNA generations, and none
  of this was tried on NVIDIA.
- **Do not report issues with this fork to ggml-org/llama.cpp.** If something breaks, turn the relevant switch off
  (below); if it still breaks on an upstream build, it is an upstream issue, otherwise it is this fork's.

## What is added

The commits are ordered feature series with upstream-style titles (`CUDA: ...`, `HIP: ...`, `tests : ...`,
`speculative : ...`, `server : ...`, `qwen4exp : ...`): tests first, then the profiling tools, the changes that help
any model on RDNA 3.5, and one series per feature (Inkling 2 fusions, decode attention, prefill attention, MoE and
dense matmuls, model and KV cache, drafting, server checkpoints, K/V row lists on AMD). Each series can be dropped on
its own when upstream absorbs it. `PATCHSERIES.md` lists the series, their switches and tests, and what upstream
would ask for before accepting each. The standalone prototypes and notes under `kernel-research/` are one last
commit and are not built by CMake.

The Inkling 2 model graph is upstream's. The glue-op fusions
(short conv, depth mix, loop controller, L2 clip, SiTU, relative-position bias) are upstream's too
(`inkling2.cu`); the fork only adds a switch to turn them off.

## Build

The usual HIP build, with rocWMMA for the WMMA kernels:

```
cmake -B build-rocm -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 \
      -DGGML_HIP_ROCWMMA_FATTN=ON -DGGML_HIP_NO_VMM=ON -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA_FA_ALL_QUANTS=OFF "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16"
cmake --build build-rocm --target llama-server llama-bench test-backend-ops
```

## Runtime switches

All are environment variables read once per process. Unset means the default.

| variable | default | effect | to disable |
|---|---|---|---|
| `GGML_CUDA_INKLING2_FUSION` | on | upstream's Inkling 2 glue-op fusions (`ggml_cuda_try_fuse_inkling2`: short conv + state store, loop controller, depth mix, L2 clip, SiTU, relative-position bias) | `=0` |
| `GGML_CUDA_FATTN_INKLING` | on | one-query decode attention over a q8_0/q4_0 KV cache with the indexed bias, contexts of `GGML_CUDA_FATTN_INKLING_MIN_KV` (65536) keys and more | `=0` |
| `GGML_CUDA_FATTN_INKLING_SMALL` | on | the same for 2..16 queries (speculative-decoding verify), from `GGML_CUDA_FATTN_INKLING_SMALL_MIN_KV` (32768) keys | `=0` |
| `GGML_CUDA_FATTN_INKLING_SMALL_SHORT` | off | `1`: the 2..16-query kernel also takes the contexts below `GGML_CUDA_FATTN_INKLING_SMALL_MIN_KV`, from 256 keys up, i.e. the verify batches on the sliding-window layers and on the full-attention layers of a context under 32k tokens. Without it they go to upstream's tile kernel, which since #31234 reads the q8_0/q4_0 cache in place (it converted all of K and V to f16 at every call before) and still reads it once per query head. The key split is sized to the context (about 20 chunks of 64..512 keys). Per call with 6 queries in the op benchmark, against that tile kernel: 1.4x less time at 1280 keys, 1.7x at 8k, 1.8-1.9x at 16k and 24k (it was 1.5x, 2.9x and 3.1x against the converting kernel). Not bit-identical to the tile kernel (different arithmetic: f16 WMMA with f32 accumulation instead of f16 accumulation; KL in the commit message). One-query decode and contexts from 32768 keys are unchanged | leave unset |
| `GGML_CUDA_FATTN_INKLING_PREFILL` | on | WMMA prefill attention with the indexed bias; `GGML_CUDA_FATTN_INKLING_BAND_MAX_KV` (16384) bounds the band bias path | `=0` |
| `GGML_CUDA_FATTN_INKLING_PREFILL_GRID` | off | `2`: above 4096 keys, the split count with the fewest workgroup passes over the WGPs (bit-identical; -7% per long call at -ub 512, no change at -ub 1024) | leave unset |
| `GGML_CUDA_INKLING_Q8_DENSE` | off | dense Q8_0 `MUL_MAT` (rows % 128, >= 64 tokens, no fusion) on RDNA 3.5 through a WMMA kernel built like the IQ4_NL MoE one, 1.2-1.45x faster than MMQ on the attention projections; not bit-identical (KL ~0.004-0.005, PPL unchanged). Inkling 2 Mini IQ4_NL, `-ub 1024`, 2026-12-16: pp2048 858 -> 890 t/s, 765 -> 792-802 at 16384 tokens of depth. `GGML_CUDA_Q8_F16_WMMA=1` takes the same matmuls first when both are set; on this model it is level with this switch in a clean round (889 / 797) and it is the faster one where every dense matmul is Q8_0 (Nanbeige4.3-3B, MiniCPM5: this switch is slower than MMQ there). | leave unset |
| `GGML_CUDA_INKLING_F32_GEMM` | off | `2` (any non-zero value): the f32 x f32 matmuls of 32..4096 tokens (Inkling 2 loop controllers) run as an LDS-tiled fp32 kernel, 2-2.6x faster, MoE router excluded (KL ~0.0008) | leave unset |
| `GGML_CUDA_FATTN_INKLING_PREFILL_V3` | off | prefill attention over whole 128-query tiles and a q8_0 cache: the f16 copy of K/V that every call makes is written head-major instead of in the cache's `[pos][head]` order, and the 128-query kernel (`fp_attn2`) reads that. `1`: K and V as `[head][pos][128]`; `2`: V as the kernel's transposed 64-key tiles, so the kernel copies them instead of transposing them once per query tile. A workgroup reads one head, so its K/V loads become contiguous (they used 256 B of every 2048 B). Same values and the same arithmetic in the same order, bit-identical output; 10-15% less kernel time at 131072 keys in the standalone harness on an otherwise idle GPU, a few % when the GPU is power-limited | leave unset |
| `GGML_CUDA_FATTN_INKLING_PREFILL_FLAGS_CACHE` | off | `1`: the prefill attention kernels' per-tile flags (a scan of the mask and relative-position index tensors, ~4 ms at 131072 keys x 1024 queries) are computed once per graph evaluation and shared by the attention layers that read the same two tensors, instead of once per layer. Bit-identical. The buffers belong to the backend context and are never moved, entries are dropped at the start of every evaluation that dispatches ops and when a node writes into either tensor; a captured graph holds the scan in front of its users and replays it | leave unset |
| `GGML_CUDA_FATTN_VEC_GQA` | off | `1`: GQA variant of the vector flash-attention kernel when decoding with an indexed bias (measured slower than the per-head kernel on gfx1151) | leave unset |
| `GGML_CUDA_INKLING_MOE` | on | dedicated IQ4_NL `MUL_MAT_ID` WMMA kernel on RDNA 3.5 | `=0` |
| `LLAMA_DSPARK_GREEDY_CHAIN` | off | Inkling 2 DSpark draft: never ask for sampled drafts, so the draft graph is always the greedy one without in-graph draws (fewer ops per draft). Since upstream #34340 a greedy request (temperature 0) gets that graph by itself; the switch forces it for every request. Probabilistic drafting (`--spec-draft-sampling probabilistic`) is then ignored | leave unset |
| `GGML_CUDA_MMID_Q8_MMQ_MIN` | `4` | RDNA 3.5: Q8_0 `MUL_MAT_ID` goes to MMQ from this many tokens (MMVQ below) | `=0` (stock table) |
| `GGML_CUDA_SSM_CONV_STATE_LONG` | on | upstream's fused conv state of a recurrent layer (CONCAT of the state and the transposed input, state store, SSM_CONV, SILU) also takes prompt batches: above 32 tokens a second kernel splits the tokens into chunks of 32, reads the input in place and stores the state from the first chunk. Without it a prompt batch builds the concat through the strided-source kernel (812 us per layer at 512 tokens x 8192 channels, against 160 us for the whole chain). Same sums in the same order, bit-identical | `=0` |
| `GGML_CUDA_CONV_2D_DW_BF16` | on | the depthwise conv takes bf16 kernels, so the PLE conv of qwen4exp runs as one direct conv instead of im2col + mul_mat (6 ms less per 512-token prompt batch). Not bit-identical to that form (summation order) | `=0` |
| `GGML_CUDA_TOPK_MOE_160` | on | upstream's fused MoE router top-k (`topk_moe_cuda`) also takes 160 experts (MiniCPM5-15B-A2.5B): sigmoid, selection bias, top 16, weight normalization and scale in one kernel instead of 8 ops per layer. It multiplies by the reciprocal of the weight sum where the separate ops divide; on this model that moves the logits like any other arithmetic change (mean KLD 0.004, the ubatch-size floor). Other expert counts are not affected | `=0` |
| `GGML_CUDA_MOE_REDUCE_WIDE` | on | upstream's fused weighted sum of the expert outputs takes up to 32 used experts instead of 15 (its matcher's node list no longer goes through the 31-node helper). MiniCPM5-15B-A2.5B (16 used) at 512 tokens: a 67 MB `MUL` and two add chains, 1.31 ms per layer, become one kernel of 0.41-0.51 ms. Same sums in the same order; the logits move at the ubatch-size floor (the kernel's multiply-add may contract). Models with 2 to 15 used experts take the fused sum either way | `=0` |
| `GGML_CUDA_F32_TINY` | off | `1`: f32 matmuls with at most 4 values per row and at most 4 rows (the stream reads, mixes and writes of static hyper-connections: NemoChonk has 245 of them per token, over n_embd x n_tokens columns) run in one elementwise kernel, one thread per column, instead of the matrix-vector kernel with rows of 3 values or BLAS (`mmf-tiny.cu`). 1572864 columns (a 512-token batch): read 433 -> 40 us, mix 464 -> 165 us, write 377 -> 40 us. The sum has another order and fused multiply-adds, so it is not bit-identical; NemoChonk Nano reproduces the logits of the default path to the resolution of the logit file (see "NemoChonk Nano") | leave unset |
| `GGML_CUDA_BF16_WMMA` | off | RDNA 3.5, prompt batches (64..4096 tokens): matmuls with 64..272 rows of at least 1024 values run on the bf16 WMMA instruction with all rows in one workgroup and a split K (`mmf-bf16-wmma.cu`). `1`: bf16 weights (BLAS widens them to f32 on every call); `2`: also q8_0 weights in that row range (MMQ runs row counts that are not a multiple of 128 on its fallback tiles). The activations are rounded to bf16 instead of being kept in f32 (bf16 weights) or quantized to 8 bits (q8_0 weights). Qwen4 hyper-connection down projections (260 rows of 8192) at 512 tokens: bf16 482 -> 300 us, q8_0 636 -> 200 us in the model | leave unset |
| `GGML_CUDA_Q8_F16_WMMA` | off | RDNA 3.5, prompt batches: dense Q8_0 `MUL_MAT` (2-D, rows % 128, K % 32, f32 activations, at least 48 columns; `=<n>` sets that minimum) on the f32-accumulating fp16 WMMA (`mmq-f16-wmma.cu`). The activations are rounded to fp16 once per call (each column scaled by a power of two), the weights are staged as fp16 with their block scale, 256 rows x up to 128 columns per workgroup. ffn_gate 10752 x 3072 at 512 columns: 2.63 -> 1.77 ms; Nanbeige4.3-3B Q8_0 pp512 838 -> 1150-1170 t/s. Not bit-identical to MMQ and closer to f32-activation arithmetic (mean KLD against it 0.0008 where MMQ has 0.0037). | leave unset; `1` for a Q8_0 dense model whose prompt speed matters |
| `GGML_CUDA_Q8_F16_WMMA_FUSE` | on (only with the switch above) | The residual `ADD` after a matmul and the SwiGLU after the gate/up matmuls are written by the matmul kernel as it stores its sums; same logits. `0` runs them as separate ops. | leave unset |
| `GGML_CUDA_Q8_F16_WMMA_REF` | off | Measurement only: the matmuls that `GGML_CUDA_Q8_F16_WMMA` would take run in a naive kernel with f32 activations and f32 sums (far slower: minutes for a few thousand tokens), the reference for KLD comparisons of activation precision. | leave unset |
| `GGML_CUDA_Q8_F16_WMMA_ID` | off | RDNA 3.5, prompt batches: `MUL_MAT_ID` with Q8_0 experts whose K is at least their row count (the gate and up projections) on the same fp16 WMMA kernel, when the experts get 40 columns each on average (`=<n>` sets that average; 160 experts with 16 used: from 400 tokens). The (token, slot) columns are sorted by expert and every expert runs its columns in tiles of up to 128. MiniCPM5-15B-A2.5B gate/up (512 x 2048, 160 experts, 16 used): 2.07 -> 1.93 ms at 512 tokens, 5.8 -> 3.4-4.8 ms at 2048 in the op benchmark. Not bit-identical to MMQ. `GGML_CUDA_Q8_F16_WMMA_ID_ANY_K=1` also takes the experts with a short K (the down projection; measured slower than MMQ). | leave unset; `1` for a Q8_0 MoE model read with large ubatches |
| `GGML_CUDA_FATTN_GQA_WMMA` | off | RDNA 3: attention over 16 queries and more (`=<n>` sets that minimum) for 4, 8 or 16 query heads per K/V head, head size 128, an f16 cache and a mask as the only bias, on the fp16 WMMA with f32 accumulation (`fattn-gqa-wmma.cu`). A pass over the keys of a K/V head serves 256 query rows (64 in the generic WMMA kernel). 32 heads over 2 K/V heads, 512 queries: 0.89 -> 0.21 ms at 512 keys, 22.3 -> 7.1 ms at 16896 keys; MiniCPM5-15B-A2.5B pp512 at 16384 tokens of depth about 2x. Not bit-identical to the generic kernel (the logits move by what a different ubatch size moves them). `GGML_CUDA_FATTN_GQA_WMMA_SPLITS=<n>` forces the K/V split count. | leave unset; `1` for such a model |
| `GGML_CUDA_FATTN_GQA_SMALL` | off | RDNA 3: attention over 1 to 16 queries (decode and the verify batches of speculative decoding) for any number of query heads per K/V head, head size 128, an f16 cache and a mask as the only bias, one or several sequences with a K/V stream each (`gq_small` in `fattn-gqa-wmma.cu`, notes in `kernel-research/nanbeige-fa/NOTES.md`). The tile loop of `GGML_CUDA_FATTN_GQA_WMMA` with the (head, query) columns packed 16 to a wave: every K/V row is read once per K/V head, where the generic kernels read it once per pair of query heads for a ratio such as 6 (Nanbeige4.3-3B: 48 heads over 8). Not bit-identical to the generic kernels; nearer than they are to an evaluation without fp16 rounding (`GGML_CUDA_FATTN_REF`). Nanbeige4.3-3B: one call at 16k keys 0.69 / 1.60 ms (1 / 8 queries) -> 0.33 ms, a server with drafts of 7 at 16k 17.6 -> 33.3 t/s; with `2`, pp512 at 16k of depth 258 -> 575 t/s. A unified cache (`kv_rows`) is not taken. `2`: prompt batches (17 queries and more) as well, in query tiles of 256 / ratio queries (32 for ratio 6); `1` leaves them on the generic kernel. `GGML_CUDA_FATTN_GQA_SMALL_MAX_Q=<n>` sets the largest batch taken itself (default 16 for `1`, no limit for `2`), `GGML_CUDA_FATTN_GQA_SMALL_MIN_KV=<n>` and `GGML_CUDA_FATTN_GQA_SMALL_PROMPT_MIN_KV=<n>` (default 64 both) set the shortest context taken with up to 16 queries and with more, `GGML_CUDA_FATTN_GQA_SMALL_SPLITS=<n>` forces the K/V split count (default: 16 workgroups in all, e.g. 2 splits for 8 K/V heads; more workgroups than the GPU has workgroup processors are slower than fewer). | leave unset |
| `GGML_CUDA_FATTN_REF` | off | Measurement only: `1` evaluates the attention op (f32 Q, f16 K and V, head size 128, a mask) without fp16 rounding of Q, the scores or the probabilities, sums in double (`gq_ref_*` in `fattn-gqa-wmma.cu`). Against a double-precision evaluation of operands dumped from a model its result is off by 3e-6 to 3e-5, where the kernels are off by 1e-4 to 2e-2. Slow: about 0.75 s for a 512-token batch over 7680 keys. The yardstick for the logits of the attention kernels on the same K/V cache. | leave unset |
| `GGML_CUDA_FATTN_DUMP` | off | Measurement only: `<path prefix>` writes Q, K, V, the mask and the result of the attention ops number `GGML_CUDA_FATTN_DUMP_FROM` to `FROM + GGML_CUDA_FATTN_DUMP_COUNT - 1` (every `GGML_CUDA_FATTN_DUMP_STEP`-th) to `<prefix><n>.bin`, a text header with the kernel, shapes, strides and scale, then the bytes each tensor spans. With `GGML_CUDA_DISABLE_GRAPHS=1`, or a replayed graph does not come by here. | leave unset |
| `GGML_CUDA_FATTN_TRACE` | off | Measurement only: `<n>` prints the kernel that takes each of the first n attention ops (`tile`, `vec`, `mma_f16`, `gqa_small`, `gqa_wmma`, `inkling_*`) with the query, key, head and sequence counts. | leave unset |
| `--spec-type suffix`, `LLAMA_SPEC_SUFFIX` | off | session-wide suffix drafter after SuffixDecoding (arXiv 2411.04975), see below. `LLAMA_SPEC_SUFFIX=key=value,...` overrides its parameters and does nothing without the spec type | leave `suffix` out of `--spec-type` |
| `LLAMA_SERVER_CKPT_KEEP_RESTORED` | off | llama-server, models with a recurrent state: a prompt that starts from a restored context checkpoint takes its first checkpoint at the place it was restored from, i.e. it copies the state it just loaded back out of the device. `1` keeps the restored checkpoint (moved to the end of the list, protected from eviction like one made by the current task) when its token count and positions match and nothing was decoded in between; `2` saves it anyway, compares the bytes with the restored one and logs the result (debug). One state copy less per request; same outputs | leave unset |
| `LLAMA_SERVER_CKPT_MERGE_NEAR` | off | llama-server: `N` > 0 drops the prompt break (and its checkpoint) at the start of the last user message when another checkpoint lies at most `N` tokens before it, so a short follow-up turn is two passes instead of three. An edit of the last message then restores that earlier checkpoint and re-reads up to `N` more tokens. It changes how the prompt is split into batches, and results are not bit-identical across batch splits (with or without this switch a cached prompt and the same prompt read from scratch can differ at near-tied tokens) | leave unset |
| `LLAMA_SERVER_CKPT_BUF_POOL` | off | llama-server: `1` takes the host buffer of a context checkpoint's target state from a pool: the buffers of erased checkpoints, plus one spare that a helper thread allocates and touches ahead of time (up to 3 idle buffers). Most of the checkpoint copy time was the kernel mapping the pages of a new buffer (88.7 MiB: ~25 ms -> ~5 ms). Same bytes in the checkpoint | leave unset |
| `LLAMA_SERVER_SPEC_MAX_SLOTS` | off | llama-server with a draft: `N` > 0 starts no new draft while more than `N` slots generate. A batch of several slots already shares the pass over the target; with a target whose cost grows with the tokens of the batch (MoE experts) the rejected draft tokens of every slot cost more than the accepted ones save. Outputs are what the same slots give without a draft | leave unset |
| `LLAMA_SERVER_PASS_TIMING` | off | llama-server: `1` logs one line per decoded batch (target enqueue, synchronize, draft mirror) and per context checkpoint (target and draft copy time and size), and waits for the target before a checkpoint so the copy is timed alone; `2` also synchronizes both contexts after every batch, so the device time lands on the batch that queued it (changes what it measures) | leave unset |
| `LLAMA_UBATCH_TIMING` | off | `1`: one line per ubatch with the host time of each phase: graph build, graph allocation, `set_inputs`, compute enqueue, and whether the previous graph was reused | leave unset |
| `GGML_CUDA_OP_STATS` | off | `1`: count dispatched ops and fused chains per graph evaluation; `2`: also synchronize and time each kind of op (slow) | leave unset |
| `GGML_CUDA_OP_STATS_SHAPES`, `GGML_CUDA_OP_STATS_TRACE` | off | with `GGML_CUDA_OP_STATS`: key the matmul and attention ops by shape at level 1 too; `TRACE=<n>` prints one line per dispatch of graph evaluation n. While a HIP graph is captured the stats also count the kernels each op launches | leave unset |
| `GGML_CUDA_STEP_TIMING` | off | `1`: one line per graph evaluation with its mode (direct, capture, replay), the host time to enqueue it and the time the stream needs to drain; synchronizes around every evaluation | leave unset |
| `GGML_CUDA_MMID_ROUTE_STATS` | off | `1`: per-shape histogram of experts touched by small `MUL_MAT_ID` batches, printed at exit (synchronizes the stream) | leave unset |
| `LLAMA_SPEC_NGRAM_RS` | off | `1`: keep recurrent rollback states for the longest n-gram draft too (hybrid/recurrent targets) | leave unset |
| `LLAMA_SPEC_HYB_DM_ADAPT`, `LLAMA_SPEC_HYB_NG_GROW`, `LLAMA_SPEC_HYB_NG_CAP` | off | hybrid n-gram + draft-model heuristics: `K,thr,n` cuts draft-model drafts to n when the rolling acceptance over K steps is below thr; `c0,cmax` grows the n-gram cap from c0 to cmax on full accepts; `N` fixed n-gram cap | leave unset |
| `GGML_CUDA_GET_ROWS_SHORT` | off | `1`: `GET_ROWS` of at least 1024 float rows of at most 1024 values copies 4096 values per block instead of one row per block (the pooled keys of a k-pool indexer); a copy, bit-identical; 1.3-1.8x faster in the op benchmark | leave unset |
| `LLAMA_DSPARK_TOPK_LOG` | off | `<path>`: append the DSpark draft's top-3 ids and probabilities per drafted position and the server's verify results to the file (turns off the draft's backend sampling) | leave unset |
| `LLAMA_LORA_UNIT_SCALE_SKIP` | on | a LoRA delta whose scale (alpha/rank x adapter scale) is exactly 1 gets no `SCALE` node; for a single token upstream's mat-vec + bias fusion then computes `B (A x)` + add in one kernel. Same values | `=0` |
| `LLAMA_LORA_CAT_A` | `1` | at adapter load, stack the `lora_a` of the weights of a layer that read the same input; a single-token graph computes the stacked product once. `1`: the group known for the architecture (Inkling 2: `attn_q,attn_rel,attn_sink_proj,attn_gate`; none for other models), or a comma list of tensor names within a layer. Same values, +1.5% decode with the Inkling 2 attention adapter | `=0` |
| `LLAMA_LORA_MERGE` | off | `f32`, `f16` or `q8_0`: at adapter load, keep a copy of every adapted matrix with the delta added (`q8_0`: Q8_0 weights only, stochastic rounding with a fixed seed); a graph with only that adapter on the weight at scale 1 multiplies with the copy and adds no delta, so it runs at the speed of the base model. Costs the memory of the copies (615 MiB for Inkling 2 Mini's attention in Q8_0) and about 3 s at load. Logits at the model's arithmetic floor from the unmerged adapter, not identical | leave unset |
| `LLAMA_SERVER_LORA_KEEP_CACHE` | off | `1`: llama-server keeps the slot's tokens, context checkpoints and prompt cache when the LoRA scales of a request differ from those the state was made with (experiment: the reused context is not what the new scales would compute) | leave unset |
| `LLAMA_BENCH_LORA`, `LLAMA_BENCH_LORA_SCALE` | off | llama-bench: attach the adapter file to every context, at the given scale (default 1) | leave unset |
| `GGML_CUDA_FATTN_INKLING_DEBUG`, `GGML_CUDA_INKLING_MOE_DEBUG` | off | log which calls the dedicated kernels take or reject | leave unset |

`GGML_CUDA_DISABLE_FUSION=1` (upstream) turns off every fusion. The J=16 `MUL_MAT_ID` tile choice on RDNA 3.5 has no
switch. With every switch above at `0` the fork's dedicated kernels are bypassed and the stock upstream kernels run
(upstream has the indexed bias in its tile/vec flash-attention kernels since #33063).

Upstream's few-row MMQ (#32224, WMMA on RDNA 3.5) is chosen before MMVQ/MMQ for small batches where it applies, so the
`GGML_CUDA_MMID_Q8_MMQ_MIN` crossover only matters for the batches it does not take.

`llama-routing-dump` (examples/routing-dump) is a separate binary that writes the MoE router's top-k expert ids and
weights of every layer visit to `ROUTING_DUMP`; PATCHSERIES.md series 15 has the format.

## Always on, without a switch

- Upstream's fused relative-position bias (`rel_bias`, the PAD MUL_MAT SUB chain) runs as an LDS-tiled kernel with
  coalesced weight reads instead of `rel_bias_f32`; same k order and multiply-add, bit-identical (was
  `GGML_CUDA_INKLING2_TABLE_TILED=1`).
- Prefill attention over whole 128-query tiles runs `fp_attn2`, with the tile loop reordered around its memory
  traffic: the next K/V tile loads overlap the WMMAs, and the far key tiles read no mask or index rows. Same arithmetic
  in the same order as `fp_attn`, bit-identical; 20-25% less time per call from 16k keys up (was
  `GGML_CUDA_FATTN_INKLING_PREFILL_V2=1`).
- The host fill of the relative-position index tensors (`attn_inp_rel_pos`, `_swa`, I32 `[n_kv, n_tokens]`, ~537 MB
  per 1024-token ubatch at 128k keys) snapshots the cell positions once, fills each token row with a branch-free
  subtract-and-clamp on min(8, cores) threads and writes straight into the host input buffer. Bit-identical
  (`test-rel-pos-fill`); 8x faster than the old loop in a CPU micro-benchmark (was `LLAMA_INKLING_REL_POS_FAST=1`).

Removed on 2026-12-10 as experiments that did not pay: `GGML_CUDA_FATTN_INKLING_PREFILL_GRID=1` and the `_QT` /
`_SPLITS` forcing knobs, `GGML_CUDA_FATTN_INKLING_PREFILL_Q8`, `LLAMA_INKLING_KV_ROT`, `GGML_CUDA_MMQ_J_MAX` and
the router mode `GGML_CUDA_INKLING_F32_GEMM=1` (any non-zero value now means `2`). Setting the others, or the three
switches above, does nothing. `GGML_CUDA_FATTN_VEC_GQA` is now off by default.

Removed on 2026-12-16: `GGML_CUDA_MMVQ_Q8_CACHE` (the fork's Q8_1 activation cache; upstream's #34122 covers what it saved, see "Housekeeping" below). Setting it does nothing.

## Qwen4-35B-A3B prompt batches

Where a 512-token prompt batch of the Q8_0 model goes on gfx1151, what was changed and what did not pay:
`kernel-research/qwen4-prefill/NOTES.md`. Changed without a switch (same arithmetic per element): the MoE weighted
reduction launches its blocks in memory order (579 -> 192 us per layer), the hyper-connection pre/post kernels index
their rows through a 2-D grid instead of dividing in every thread.

Switches that are off by default and help this model: `GGML_CUDA_INKLING_Q8_DENSE=1` (the dense q8_0 projections,
attn_qkv_gate 1827 -> 1083 us) and `GGML_CUDA_BF16_WMMA=2`. Neither is bit-identical; on this model any change of
arithmetic moves the mean KLD to the same ~0.008 (a 256-token ubatch instead of 512: 0.0078).

## Nanbeige4.3-3B prompt batches

Looped dense 3B model (22 stored layers run twice, hidden 3072, ffn 10752), Q8_0. A prompt batch is 78% dense matmuls
on MMQ. With `GGML_CUDA_Q8_F16_WMMA=1`: llama-bench pp331 670-725 -> 1000, pp512 838 -> 1150-1170, pp2048 765 -> 1003 t/s,
tg128 unchanged (28.4); classification-shaped requests through llama-server (~331 prompt tokens, one output token)
660 -> 920-935 t/s with one slot, 890-940 with 4 to 16 slots. Profile, floors, ablations, the KLD reference and what
did not pay: `kernel-research/nanbeige-prefill/NOTES.md`.

## MiniCPM5-15B-A2.5B

MoE model with 160 experts of 512 (16 used per token), 32 query heads over 2 K/V heads, Q8_0. The router's top-k
chain and the weighted sum of the expert outputs run as one kernel each by default (`GGML_CUDA_TOPK_MOE_160`,
`GGML_CUDA_MOE_REDUCE_WIDE`: 775 -> 532 dispatches per decoded token; `=0` gives the separate ops). Switches that
help it and are off by default: `GGML_CUDA_FATTN_GQA_WMMA=1` (prompt-batch attention, 3-4x per call),
`GGML_CUDA_Q8_F16_WMMA=1` and `GGML_CUDA_Q8_F16_WMMA_ID=1` (dense and expert gate/up matmuls of a Q8_0 file on the
fp16 WMMA). Q8_0, llama-bench medians over interleaved rounds, from the two fusions at `0` to every switch: pp512 1400-1450 -> 1750-1870 t/s, pp2048 1340 -> 1810-1830 (2280-2300
with `-ub 2048`, where the base build has 1370-1530), tg128 62 -> 64.5; at 16384 tokens of depth pp512 530-540 ->
1120-1130 and pp2048 505-515 -> 1080, tg128 53.5 -> 55.3. Q4_K_M with the two fusions and the attention kernel: pp2048
1485 -> 1800, tg128 87.7 -> 92.7, pp512 at depth 16384 560 -> 1050-1100. With the two fusions at `0` and the other
switches unset the logits of the separate ops are reproduced; the fusions give a mean KLD of 0.004 against those and
every switch 0.005, where a 256-token ubatch against a 512-token one gives 0.004.
The DSpark draft of this model does not pay (within 4-6% of no draft at its best setting, a loss on prose and with
several slots); `LLAMA_SERVER_SPEC_MAX_SLOTS=1` keeps a server that has it at the no-draft speed under load.
Profile, floors, the KLD table and what did not pay: `kernel-research/minicpm5/NOTES.md`.

## NemoChonk Nano

MoE model with 512 MXFP4 experts in a latent of 768 (10 used), recurrent GDP layers, 8 attention layers with an
indexer, and three residual streams mixed by static hyper-connections; everything but the experts Q8_0. It needs
upstream 18e1bd7e5 or later. `GGML_CUDA_F32_TINY=1` runs the 245 stream matmuls of a token (1 x 3, 3 x 3 and 3 x 1
weights over n_embd x n_tokens columns) in one elementwise kernel: llama-bench pp2048 532 (upstream) -> 556 (this
tree) -> 610 t/s and pp512 550 -> 593 -> 684 (medians of four interleaved rounds), with the logits of the default path reproduced to the resolution of the logit file (mean KLD 0,
same top token 100%; this model's logits do not depend on the ubatch size, so its floor is zero). Decode is
unchanged (tg128 29.0, 70-78% of the bandwidth roof). `GGML_CUDA_INKLING_F32_GEMM=2` (the router) and
`GGML_CUDA_Q8_F16_WMMA=1` (the dense projections, which upstream's MMQ already runs at 15-16 TFLOPS) change the
logits by a mean KLD of 0.0015-0.002 each for at most 4-5% of prompt throughput: left off. The model's own MTP block
(`--spec-type draft-mtp --spec-draft-n-max 1`) gives 27.5 -> 36-38 t/s for one request and 45 -> 49-54 t/s with two
streams; more draft tokens do not help one request and cost 15-25% with four streams. What was tried and did not
pay (the experts on the fp16 WMMA kernel, a row-grid concat, a larger ubatch), the bytes a token reads and files with
smaller dense tensors: `kernel-research/nemochonk/NOTES.md`.

## Suffix drafter

`--spec-type suffix` adds a drafter without a model (`common/suffix-draft.*`). It keeps one token log per server
process with every prompt and every generated token of every slot, across requests, and drafts the continuation
that followed the longest and most frequent earlier occurrences of the current context's suffix. Listed with a draft
model (`--spec-type suffix,draft-dspark`) it drafts first and the draft model takes the steps it declines, the same
way `ngram-simple` combines with a draft model. It counts as an n-gram drafter for `LLAMA_SPEC_NGRAM_RS` and
`LLAMA_SPEC_HYB_NG_GROW` / `LLAMA_SPEC_HYB_NG_CAP`.

- Index: a hash chain over the grams of `k` tokens (8 bytes per token, O(1) per appended token). The occurrences
  of the last `k` tokens are walked most recent first, up to `cand` of them, and each is compared backwards for up to
  `pmax` tokens. That gives what a suffix-tree walk gives (the node of every pattern length `p` and its count) for the
  occurrences it looks at.
- Draft: as in the paper, for each `p` the path follows the most frequent next token, `D` multiplies by its share
  of the occurrences, the path is at most `alpha * p` tokens, and the path with the highest score (the sum of `D`,
  an estimate of the accepted tokens) wins. It is used when the score reaches `tau`. Not in the paper: `D` also
  multiplies by `q(m) = qmax * (1 - 2^-(m / qhalf))` per token, `m` being the length matched so far plus
  `qcount * log2(agreeing occurrences)`, and the path ends when `D` falls below `dmin`. A single occurrence has a
  share of 1 at any pattern length, but a 4-token match was right about half the time and a 16-token match 9 times in
  10 on recorded agent traffic. `qhalf=0` gives the paper's `D`.
- Prompts repeat the previous prompt, so only what follows the longest common prefix with one of the last
  `streams` token sequences is appended. Beyond `max` tokens the older half of the log is dropped.

Defaults: `k=4,pmax=48,alpha=2,nmax=48,cand=32,walk=256,dmin=0.34,tau=6,qhalf=4,qmax=0.97,qcount=2,streams=8,max=8388608`.

The log is shared by all slots of the process: a draft can come from another request's tokens. Drafts are only
proposals that the target verifies, so outputs do not depend on the log, but timing does.

`kernel-research/suffix-draft/` has an offline simulator (`sim.cpp`: replays tokenized transcripts through the
drafter and through the `ngram-simple` search), `prep_tokens.py` (tokenizes recorded chat requests through a server's
`/apply-template` and `/tokenize`) and `replay.py` (replays recorded conversations greedily against a server and
compares speed, acceptance and outputs between two runs).

## Tests

`-o FLASH_ATTN_EXT` has prompt-batch cases with 4, 8 and 16 query heads per K/V head (with `GGML_CUDA_FATTN_GQA_WMMA=1`;
`FA_CAUSAL_MASK=1` gives them the mask of a prompt batch instead of a random one), `-o MUL_MAT_ID` the
MiniCPM5-15B-A2.5B expert shapes (with `GGML_CUDA_Q8_F16_WMMA_ID=1`), `-o TOPK_MOE` and `-o MOE_REDUCE` its router and
its 16-expert sum (fused by default; `GGML_CUDA_TOPK_MOE_160=0` and `GGML_CUDA_MOE_REDUCE_WIDE=0` give the separate ops).
`-o MUL_MAT` (with `GGML_CUDA_Q8_F16_WMMA=1`) has the Nanbeige4.3-3B q8_0 shapes at 32..2048 columns and `-o FFN_BLOCK` the
gate/up/SwiGLU/down/add chain that the same switch fuses.
`-o MUL_MAT` (with `GGML_CUDA_F32_TINY=1`) has the NemoChonk hyper-connection shapes, and `-o MUL_MAT`, `-o MUL_MAT_ID`,
`-o CONCAT` and `-o PAD` its dense, MXFP4 expert and GDP q/k/v and pad shapes (upstream kernels).
`-o SSM_CONV_STATE` has the prompt-batch cases of the fused conv state, `-o MUL_MAT` (with `GGML_CUDA_BF16_WMMA=2`) the
Qwen4 hyper-connection shapes, `-o CONV_2D_DW` the PLE conv with a bf16 kernel.
`test-backend-ops -o FLASH_ATTN_EXT` and `-o MUL_MAT_ID` compare each added path against the
CPU backend (`-o MUL_MAT_VEC_SHARED`, written for the removed Q8_1 cache, now covers upstream's shared quantization); the 24/8-head `FLASH_ATTN_EXT` indexed-bias cases (kv 65536 / 32768 / 4096) reach the dedicated decode,
small-batch and prefill kernels. Upstream's `SITU`, `L2_CLIP`, `REL_BIAS`, `SHORT_CONV`, `DEPTH_MIX` and `LOOP_CTRL` cases
cover its Inkling 2 fusions. `test-flash-attn-indexed-bias` compares the indexed bias against the CPU backend on the Inkling 2 shapes in the
cache layout (decode, verify and prefill, with `TEST_INDEXED_BIAS_DUMP` / `TEST_INDEXED_BIAS_REPLAY`). `test-rel-pos-fill`
(CPU only) compares the fork's relative-position index fill with the original loop. `test-suffix-draft` (CPU only) checks
the suffix drafter.

## Housekeeping (2026-12-16)

Measured on the rebased tree (`ca9b9bcc6`), on a GPU shared with an idle server:

- Rebase check that was still owed, Qwen4-35B-A3B Q4_K_M (the Q8_0 file did not fit next to the models being served):
  the logits of the previous base are reproduced (code 8 x 4096: mean KLD 0.000000, maximum 6e-5, same top token
  100%; a 256-token ubatch on either build: 0.0082, and the two builds agree with each other there too). llama-bench,
  two interleaved rounds, before -> after: pp512 972, 1066 -> 1053, 932 t/s; tg128 41.5, 41.5 -> 40.9, 39.4; at 32768
  tokens of depth pp512 766, 754 -> 800, 799 and tg128 37.9, 35.9 -> 37.8, 37.5. Three more rounds of tg128
  alone: 35.4, 41.4, 41.7 before and 39.2, 41.6, 41.2 after (the first round was disturbed on both builds): decode is unchanged.
- `GGML_CUDA_MMVQ_Q8_CACHE` is removed (the Q8_1 activation cache of series 3). Since #34122 upstream's fused `RMS_NORM` x weight writes the Q8_1 rows for the products that read it, and on top of that the cache no longer saves anything that can be measured. Inkling 2 Mini IQ4_NL (q8_0 cache, the server's switches), a decoded token: 1980 dispatches and 1.08 kernels per `MUL_MAT` with the cache on and off (2508 and 1.06 with a LoRA adapter on the attention), llama-bench tg128 over three interleaved rounds 36.06 / 36.14 / 35.93 t/s with it and 36.10 / 36.16 / 36.29 without, 32.35 / 32.99 / 33.05 against 31.75 / 33.02 / 33.02 at 16384 tokens of depth; llama-server with the DSpark draft, the same four prompts: the same tokens and accepted drafts, 31.8 against 31.4 t/s in the round without a cold start. Nanbeige4.3-3B Q8_0: 534 dispatches and 1.01 kernels per `MUL_MAT` either way. Qwen4-35B-A3B Q4_K_M is the one model measured where the cache still saved launches (1.46 against 1.51 kernels per `MUL_MAT`, 22 per token): tg128 41.62 / 41.24 t/s with it, 41.41 / 41.05 without and 41.27 / 41.40 on the tree without the cache code, at most 0.5% and inside the spread of the rounds. MiniCPM5-15B-A2.5B Q8_0: 532 dispatches and 1.01 kernels per `MUL_MAT` either way.
- `GGML_CUDA_INKLING_Q8_DENSE` is kept: the Inkling 2 Mini server sets it and it still pays there (prompt batches
  +3.5-4.5%, table above; tg64 unchanged at 36.0 / 35.9 t/s), although `GGML_CUDA_Q8_F16_WMMA` beats it on the models
  made of dense Q8_0 matmuls.

## Rebase onto 18e1bd7e5 (2026-12-22)

222 upstream commits, among them the NemoChonk model (#35028), its MTP (#35052) and recurrent rollback (#35206).
Dropped: `CUDA: mmvq: quantize activations shared by consecutive products once` (the Q8_1 activation cache) together
with the commit that removed it again on 2026-12-16; nothing else, upstream has not absorbed a whole fork commit. 73
commits are carried, 22 of them adapted.

Changed, because upstream moved or changed what the fork hooks into:

- #35075 split `tests/test-backend-ops.cpp` into one file per op group (`tests/test-backend-ops/{gemm,conv,attention,
  recurrent,fusion,other}.cpp`), and `--check-groups` fails a case that is registered from the wrong file. The fork's
  cases moved with their group: every `MUL_MAT` / `MUL_MAT_ID` case (also the perf cases that sat between the
  attention ones) to `gemm.cpp`, `MUL_MAT_VEC_SHARED`, the LoRA delta, `TOPK_MOE` and `MOE_REDUCE` to `fusion.cpp`,
  `FFN_BLOCK` to `other.cpp` (its output is an `ADD`), the attention cases to `attention.cpp`. No case removed.
  `FA_CAUSAL_MASK=1` no longer replaces the mask of upstream's sparse-mask cases (those with `n_kv_max`, #32741), which
  promise at most `n_kv_max` visible keys per query; with a causal mask they compare garbage (41 failures).
- #34340 gives the Inkling 2 DSpark draft a graph without the draw chain whenever every draw of the batch is an
  argmax, and reads the drafted tokens from `h_nextn`. That is what `LLAMA_DSPARK_GREEDY_CHAIN=1` built; the switch
  is now only the driver half (never ask for sampled drafts), the graph is upstream's. With `LLAMA_DSPARK_TOPK_LOG`
  the draft rows keep their logits and are sampled on the host as before, since the log needs them.
- #33180 and #33995 put the indexed bias into the MMA flash-attention kernel. Its template parameter sits next to
  the fork's K/V row-list parameter; the row-list variant is instantiated without the indexed bias only.
- #34215 lets `SSM_CONV` read and write BF16. The fork's fused conv state for prompt batches stays F32 (its matcher
  checks the types) and sits next to upstream's templated kernel.
- `llama-context.cpp`: the graph-reuse condition has upstream's `ggml_backend_sched_can_reuse` and the fork's ubatch
  timing; the K/V row-list probe keeps upstream's `kv_rows_active` scan, then runs the fork's several-queries probe.
- `server-context.cpp`: upstream's slot preemption and the fork's pass timing are neighbours.
- The prefill flags cache of the backend context no longer has the Q8_1 cache next to it.

Outputs, each against the build of the previous base (`aabd8861c`), wikitext 40 x 512, with the floor of that model
(the old build at a 256-token ubatch):

| model | switches | mean KLD new vs old | same top token | floor (256-token ubatch) | pp512 old -> new | tg128 old -> new |
|---|---|---|---|---|---|---|
| Nanbeige4.3-3B Q8_0 | none | 0 (max 6e-5, the resolution of the logit file) | 100% | 0 | 834 -> 1054 | 28.4 -> 28.4 |
| | `GGML_CUDA_Q8_F16_WMMA=1` | 0 | 100% | 0 | 1196 -> 1166 | 28.4 -> 28.4 |
| MiniCPM5-15B-A2.5B Q8_0 | none | 0 | 100% | 0.0041 | 1602 -> 1716 | 64.7 -> 64.8 |
| | the three switches of its section | 0 (max 7e-5) | 99.98% | 0.0018 | 1767 -> 1829 | 61.3 -> 61.3 |
| Qwen4-35B-A3B Q4_K_M | none | 0 (max 6e-5) | 99.99% | 0.0219 | 1156 -> 1275 | 41.1 -> 41.2 |
| Inkling 2 Mini IQ4_NL (q8_0 cache) | `GGML_CUDA_INKLING_F32_GEMM=2 GGML_CUDA_INKLING_Q8_DENSE=1 GGML_CUDA_FATTN_INKLING_SMALL_SHORT=1` | 0.0004 | 99.2% | 0.0010 | 892 -> 919 | 36.6 -> 36.8 |

One llama-bench round each (3 repetitions), so the speed columns say "not slower", not more; Nanbeige's 26% without a
switch is upstream's MMQ (the dense Q8_0 matmuls of NemoChonk run at 15-16 TFLOPS on it, see
`kernel-research/nemochonk/NOTES.md`). NemoChonk Nano itself: the build without switches reproduces upstream
18e1bd7e5's logits (wikitext 20 x 512 and code 2 x 4096: mean KLD 0, maximum 6e-5, same top token 100%).

Tests on the rebased tree (gfx1151): `test-backend-ops` 25229/25229 on the rebased series and 25250/25250 at the tip with the NemoChonk cases, `--check-groups` clean (35241 cases), and per
switch against the CPU backend: `-o MUL_MAT` 3115/3115 with `GGML_CUDA_F32_TINY=1`, with `GGML_CUDA_BF16_WMMA=2`, and
with `GGML_CUDA_INKLING_F32_GEMM=2 GGML_CUDA_INKLING_Q8_DENSE=1`; `-o MUL_MAT,FFN_BLOCK` 3122/3122 with
`GGML_CUDA_Q8_F16_WMMA=1` (`FFN_BLOCK` 7/7 with `_FUSE=0`); `-o MUL_MAT_ID` 1804/1804 with
`GGML_CUDA_Q8_F16_WMMA_ID=1` and with `GGML_CUDA_INKLING_MOE=0 GGML_CUDA_MMID_Q8_MMQ_MIN=0`; `-o FLASH_ATTN_EXT`
4976/4976 with `GGML_CUDA_FATTN_INKLING_SMALL_SHORT=1 GGML_CUDA_FATTN_GQA_WMMA=1
GGML_CUDA_FATTN_INKLING_PREFILL_FLAGS_CACHE=1 GGML_CUDA_FATTN_INKLING_PREFILL_GRID=2`, with
`GGML_CUDA_FATTN_GQA_WMMA=1 FA_CAUSAL_MASK=1`, with `GGML_CUDA_FATTN_INKLING_PREFILL_V3=1 GGML_CUDA_FATTN_VEC_GQA=1`
and with the three `GGML_CUDA_FATTN_INKLING*=0`; `-o TOPK_MOE,MOE_REDUCE,SSM_CONV_STATE,CONV_2D_DW` 746/746 with
their four switches at `0`; `-o SITU,L2_CLIP,REL_BIAS,DEPTH_MIX,LOOP_CTRL` 86/86 with `GGML_CUDA_INKLING2_FUSION=0`;
`-o GET_ROWS` 267/267 with `GGML_CUDA_GET_ROWS_SHORT=1`; `-o MUL_MAT,MUL_MAT_ID,FFN_BLOCK,MOE_REDUCE,TOPK_MOE` 5637/5637
with `GGML_CUDA_DISABLE_FUSION=1`; `test-flash-attn-indexed-bias`, `test-rel-pos-fill`, `test-suffix-draft` pass.

Not checked at this rebase: a build of every intermediate commit (only the tip was built), llama-server with the
Inkling 2 DSpark draft (the path #34340 changed under `LLAMA_DSPARK_GREEDY_CHAIN`), the suffix drafter and the LoRA
switches in a server, the K/V row lists in a qwen4exp model, Qwen4-35B-A3B Q8_0, and any model at depth. Check the
DSpark draft (accepted tokens and speed against the running build) before a server moves to this base.

Checked on 2026-12-25: llama-server with Inkling 2 Mini IQ4_NL, a q8_0 cache, the DSpark draft at 7 tokens and
`LLAMA_DSPARK_GREEDY_CHAIN=1`, against a build of the previous base. It aborted on the first request in the MoE kernel
(`mmq-inkling-moe.cu`): since #34173 upstream's tile list can be shorter than the plan of that kernel, for batches of up
to 18 tokens. Fixed, with `-o MUL_MAT_ID` cases of 1 to 17 tokens over 128 experts. With the fix: right answers on prose,
code, an edit and a 16k-token prompt, decode speed and accepted drafts level with the previous base or slightly better.

Known and unchanged: `test-backend-ops -o SHORT_CONV` with `GGML_CUDA_INKLING2_FUSION=0` (see the previous rebase).

## Rebase onto 0da2b846c (2026-12-14)

148 upstream commits. Dropped: nothing; upstream has not absorbed a whole fork commit since the last rebase. All 64
commits are carried, 13 of them adapted.

Upstream now overlaps two of the fork's changes without replacing them:

- #34122 lets the fused `RMS_NORM` x weight write the Q8_1 rows for the matrix-vector products that read it, which is
  the main case of `GGML_CUDA_MMVQ_Q8_CACHE` (the projections of an attention block). The cache was kept as the second
  lookup, for products whose activations no fused norm produced, until 2026-12-16 (removed, see "Housekeeping").
- #31234 lets the tile flash-attention kernel read a q8_0/q4_0 cache in place. That is the kernel the 2..16-query
  batches below 32768 keys take without `GGML_CUDA_FATTN_INKLING_SMALL_SHORT`, so the default path got 1.3-2x faster
  per call (16384 keys, 6 queries: 1670 -> 990 us in the op benchmark) and the switch gains less than it did (still
  1.4-1.9x per call, see the table).

Changed, because upstream moved or changed what the fork hooks into:

- #34513 moved the matmul dispatch out of `ggml-cuda.cu` into `mm.cu` and the Inkling 2 fusion matchers out of
  `fusion.cu` into `inkling2.cu`. The fork's early exits (`GGML_CUDA_INKLING_F32_GEMM`, `GGML_CUDA_BF16_WMMA`,
  `GGML_CUDA_Q8_F16_WMMA`), the `GGML_CUDA_MMID_ROUTE_STATS` block and the `GGML_CUDA_INKLING2_FUSION` check moved
  with them.
- #34725 split `common.cuh`. The Q8_1 cache and the prefill flags cache of the backend context are in
  `common-context.cuh`; the fork's kernel files include the split headers they use.
- #33024 lets `MUL_MAT` and `MUL_MAT_ID` write a BF16 result. The fork's matmul kernels write F32 only: the ones in
  `mm.cu` already checked the result type, the IQ4_NL MoE kernel and `GGML_CUDA_INKLING_Q8_DENSE` in `mmq.cu` now do.
  The memory-order launch of the MoE weighted reduction is ported to upstream's kernel templated by the result type.
- #34207 computes the hyper-connection weights inside `dsv4_hc_pre`; the 2-D grid indexing is ported to that kernel.
- #31234: the tile kernel's K/V row-list variant passes its flag through upstream's quantized tile loads (the variant
  itself is still taken for an f16 cache only).
- test-backend-ops: the fork's cases sit next to upstream's new ones; no case removed.

No behaviour of a fork switch changed. Outputs: Nanbeige4.3-3B Q8_0 reproduces the logits of the previous base with
`GGML_CUDA_Q8_F16_WMMA` on and off (mean KLD 0, the resolution of the logit file; wikitext 100 x 512 and code
8 x 4096). Inkling 2 Mini IQ4_NL (q8_0 cache, wikitext 100 x 512, `GGML_CUDA_INKLING_F32_GEMM=2
GGML_CUDA_INKLING_Q8_DENSE=1 GGML_CUDA_FATTN_INKLING_SMALL_SHORT=1`) moves by a mean KLD of 0.0004 with the same
perplexity (7.0992 against 7.0997), where a 256-token ubatch on either build moves it by 0.0023; with 256-token
ubatches the two builds give the same logits. Op benchmark of the matmul, `MUL_MAT_ID`, hyper-connection, `GET_ROWS`
and depthwise conv cases (496 cases, two interleaved rounds): geometric mean of the time 0.99 of the previous base.

Known and unchanged: `test-backend-ops -o SHORT_CONV` with `GGML_CUDA_INKLING2_FUSION=0` aborts in upstream's
`ssm-conv.cu` ("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15"): the test has conv widths that only the fused kernel
implements. `-o FLASH_ATTN_EXT -p n_cells=` with `GGML_CUDA_FATTN_ROWS_WMMA=0` reports 0/0, because that mode declares
the row lists unsupported.

## Rebase onto 42db93ea2 (2026-12-10)

Dropped, because upstream now has the same thing (upstream's code is used):

| fork commit | upstream |
|---|---|
| `87fce1d93` CUDA/HIP indexed bias + Inkling 2 graph (#32740 remainder) | #33063, #33053, #33178 (API now `ggml_flash_attn_ext_set_bias`) |
| `5466cafa8` normalized depth states once, `c76aab8d8` glue chains together in the graph | #32948, #33060, #33726 graph |
| `3b7ae415e` fused Inkling 2 glue-op chains | #33060, #33726, #33925, #33507, #33504 |
| `0472dcb86` compact bias table (PAD MUL_MAT SUB) | #33726 rel-bias fusion |
| `0ede8941f` L2_NORM row clip | #33060 L2 clip fusion |
| `a5c68ade7` multi-token short conv (`GGML_CUDA_INKLING2_CONV_MT`) | #33060/#33504: the short-conv fusion takes any token count |
| `4f0fbb33a` SiTU without a per-expert scale (`GGML_CUDA_INKLING2_SITU_PLAIN`) | #33060 SiTU fusion matches that chain |
| `f6c5c9e11` top-k MoE norm by `sum + eps` (`GGML_CUDA_TOPK_MOE_NORM_EPS`) | #32943 |

Changed: the GQA vec variant and the dedicated decode/small-batch/prefill kernels now take upstream's
`fattn_bias_indexed` and add the bias in F32 (upstream's semantics, was rounded to half); `GGML_CUDA_INKLING2_FUSION`
gates upstream's fusions; the standalone `test-flash-attn-indexed-bias` is gone (upstream's
`test_flash_attn_ext_bias_indexed` cases cover the same shapes); `GGML_CUDA_OP_STATS` hooks sit in upstream's
`ggml_cuda_graph_evaluate_and_capture` after the internal async join.

The `inkling-hybrid` commits (main..f945bfaa8: prefill kernels V2/V3, flags cache, Q8_DENSE, F32_GEMM, SMALL_SHORT,
REL_POS_FAST, the server checkpoint switches, the suffix drafter) are carried on top, every switch still off by
default. `GGML_CUDA_INKLING2_TABLE_TILED` now replaces upstream's `rel_bias_f32` instead of the fork's former TABLE
kernel; `LLAMA_INKLING_REL_POS_FAST` fills upstream's index tensor (no kv_rows, key j is cell j);
`LLAMA_SERVER_CKPT_KEEP_RESTORED` protects the kept checkpoint in upstream's rewritten eviction loop; the PREFILL_V2
band path adds the bias in F32 like the other kernels; `test-flash-attn-indexed-bias` is back (it covers the cache
layout and the prefill/verify shapes that `test-backend-ops` does not), on the non-deprecated bias API.

One line of upstream's `fattn-vec.cuh` is changed back: the mask pointer of the indexed-bias variants keeps its null
check (`mask ? ... : nullptr`). Without it clang 21 for gfx1151 emits the K/V row loads of the q8_0/q4_0 kernels two
per clause with a wait after each, and one-query decode attention at 32768 keys takes 812-839 us instead of 405-441
(q8_0) and 498-505 instead of 350-368 (q4_0). No switch: the arithmetic is unchanged. To check after a compiler or
upstream change: `FA_PERF_INDEXED_BIAS=1 test-backend-ops perf -o FLASH_ATTN_EXT -p
'hsk=128,hsv=128,nh=8,nr23=\[3,1\],kv=32768,nb=1,'`; the q8_0 line should be at or below the line without the bias.
