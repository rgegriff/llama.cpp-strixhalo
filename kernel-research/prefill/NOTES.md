# Inkling 2 Mini prefill on gfx1151: where a ubatch goes, and two switches

Model: the Inkling 2 Mini "IQ4_NL-B" mix (14.5 GiB; llama-bench labels it Q8_0: IQ4_NL experts, q8_0 dense/attention).
24 layers, 6-17 looped 3x (48 visits); full attention on layers 5/11/17/23 (8 visits per ubatch), the rest a 1024-token
window. q8_0 KV, flash attention on, `GGML_CUDA_INKLING2_FUSION=1 GGML_CUDA_FATTN_VEC_GQA=0`.

## Baseline (llama-bench, 2 reps, tok/s)

| depth | pp512 | pp2048 |
|---|---|---|
| 0     | 852 ± 41 | 758 ± 3 |
| 8k    | 682 ± 55 | 716 ± 4 |
| 32k   | 577 ± 24 | 611 ± 2 |
| 128k  | 382 ± 23 | 421 ± 2 |

pp512 is noisy (±25-55); use pp2048 for comparisons.

ubatch (pp4096, -b 4096): -ub 512 745 / 626 (d0 / d32k), 1024 766 / 641, 2048 776 / 622, 4096 741 / 560.
-ub 1024 is the best overall, about +3%.

## Op breakdown (GGML_CUDA_OP_STATS=2, one 512-token ubatch, synchronized ms)

d0, 748 ms total:

| item | ms | share | roofline note |
|---|---|---|---|
| MoE MUL_MAT_ID gate_up + down (IQ4_NL WMMA kernel) | 224 | 30% | 2.97 / 1.71 ms per call vs WMMA iu8 floor 0.87 / 0.43; ~1/3 of peak (moe/NOTES.md) |
| dense q8_0 MUL_MAT (3072, 3072x2304, 1024, 384, 24 rows) | 146 | 20% | 2304x3072 x 512: 0.73 ms = ~10 TOPS vs ~50 int8 peak, 5x gap |
| f32 MUL_MAT (4608x64, 64x2304, 2304x128, 5x2304) | 104 | 14% | 0.3 GFLOP in 331 us: ~1 TFLOPS, 10x gap |
| bias table chain (fused PAD+MUL_MAT+SUB) | 55 | 7% | scalar dot per output, strided weight reads; fixed below |
| flash attention | 40 | 5% | window layers: n_kv 1536, 1.27 ms per call |
| short conv chains (SSM_CONV+3/+4) | 34 | 5% | |
| norms, CONCAT, other glue | ~145 | 19% | |

At depth only flash attention grows. At 128k one full-attention call (n_kv 131072, 512 queries) takes 61 ms, which is
0.82 TFLOP at ~13.5 TFLOPS, ~23% of the fp16 WMMA peak. At 8 calls per ubatch that is ~490 ms against ~650 ms of
everything else, so at 128k attention is ~43% of a ubatch; at 32k ~15 ms per call, ~16%.
The q8_0 -> f16 K/V conversion and the flag scan (mask + int32 index, n_kv x n_q) run on every call. By traffic
estimate they are ~6 ms of the 61 at 128k. That is real but not the main cost.

## What was built

1. `GGML_CUDA_INKLING2_TABLE_TILED=1` (default off). The bias table `tab = W r - s` ran one scalar dot per output,
   with weight reads strided across threads. The new kernel stages 64 bins x 64 (head, token) rows through LDS, 16 k
   at a time, 4x4 outputs per thread. It keeps the k order and the `sum += w*r` multiply-add.
   1150 -> 249 us per call (4.6x), about 43 ms saved per 512-token ubatch.
   Correctness: test-backend-ops -o INKLING2_TABLE 4/4. In-model KL at 2k tokens vs the default path is 0.000000,
   max 0.000051, same top-1 100%, identical to a rerun of the default path itself (the run-to-run floor).
2. `GGML_CUDA_FATTN_INKLING_PREFILL_GRID=1` (default off), plus `_QT` and `_SPLITS` overrides. At a 512-token ubatch
   the prefill attention kernel launches only 32 (window) or 64 (full) workgroups on 40 CUs, so this splits the keys
   until there are >= 4 workgroups per CU. FLASH_ATTN_EXT 4370/4370. KL 0.0040 (the combine order changes). In model
   it is +0-5% on pp512, inside the noise, and no gain on pp2048. Not worth enabling. Occupancy is not what limits
   the long calls.
   The test-backend-ops perf cases with FA_PERF_INDEXED_BIAS use random bias indices (every tile takes the gather
   path) and run 9x slower than the model at 128k. Their ranking of QT/splits did not carry over to the model.

## Before / after (pp2048, mean of 2 interleaved rounds x 2 reps, tok/s)

| depth | default | TABLE_TILED | gain |
|---|---|---|---|
| 0    | 734 | 783 | +6.7% |
| 8k   | 701 | 731 | +4.3% |
| 32k  | 615 | 650 | +5.7% |
| 128k | 419 | 440 | +5.0% |

TABLE_TILED plus -ub 1024 (one round): 848 / 638 / 453 at d0 / 32k / 128k.

## Remaining ideas, ranked (gain x confidence / agent-hours)

1. -ub 1024 for the server: free, +3% (pp4096) up to ~+8-15% with the tiled table; check the compute buffer. 0.5 h.
2. f32 small-K matmuls (14%, ~10x off roofline): route them to an f16/WMMA path or fuse them into their consumers.
   ~+8-10%, 3-5 h.
3. Full-attention prefill kernel efficiency at depth (23% of WMMA peak; ~43% of a ubatch at 128k). Profile the
   flag-1 hot loop (rocprofv3 counters, as in moe/), try 128-key tiles and fewer rescales. +15-25% at 128k, 6-10 h.
4. q8_0 K/V read directly in the kernel instead of a full f16 copy per call, and flags derived from the band
   structure instead of scanning the n_kv x n_q index: ~+5% at 128k, 3-5 h.
5. Dense q8_0 MMQ tiles for RDNA 3.5 at n=512-1024 (20%, 5x off int8 peak): +5-10%, 4-6 h.
6. MoE kernel, the untried items in moe/NOTES.md (per-128 activation scales, dequant in the staging pass): +5-10%,
   6-10 h.
7. Window attention (n_kv 1536) is 5% at all depths. A smaller QT did not help in model. Low priority.

## Round 2 (baseline: TABLE_TILED=1, -ub 1024, as deployed)

### Measured result (pp2048 tok/s, medians of 3-4 clean runs; runs that overlapped live-server requests discarded)

| depth | baseline | F32_GEMM=2 | F32_GEMM=1 | GRID=2 | Q8=1 |
|---|---|---|---|---|---|
| 0    | 843 | 874 (+3.7%) | 880 (+4.3%) | 843 (=) | - |
| 8k   | 773 | 801 (+3.6%) | 810 (+4.8%) | 777 (=) | - |
| 32k  | 669 | 690 (+3.1%) | 679 (noisy) | 673 (=) | - |
| 128k | 456 | 464 (+1.8%) | 466 (+2.2%) | 456 (=) | - |

KL at 8k (-ub 1024, vs the baseline; a rerun of the baseline gives 0.000000, max 0.000061):
F32_GEMM=1 0.00453 (max 0.55, top-1 98.2%); F32_GEMM=2 0.00077 (max 0.064, top-1 99.1%); GRID=2 and Q8=1 0.000000.

### 2. f32 small-K matmuls: `GGML_CUDA_INKLING_F32_GEMM`

The loop controllers (down K=4608 -> 64, gain/forget K=64 -> 2304) and the MoE router (K=2304 -> 128) are f32 x f32
and ran through BLAS at ~1 TFLOPS. The new kernel uses 64x64 tiles, 64 threads with 8x8 outputs each, float4 loads and
a deterministic split-K. At 512 / 1024 tokens: down 207 -> 80 / 393 -> 168 us, gain 82 -> 43 / 161 -> 81 us, router
193 -> 80 / 323 -> 144 us. test-backend-ops MUL_MAT f32 298/298.
It is not bit-identical (a different fp32 summation order). On the router that flips near-tied expert choices, so
mode 1 (everything) is KL 0.0045. Mode 2 leaves the router on BLAS: KL 0.0008, almost the same speed.
It is still ~3x off the bandwidth floor (ctrl_down reads 9.4 MB, a ~47 us floor).

### 3. Full-attention kernel at depth

A realistic perf case was needed first. `FA_PERF_INDEXED_BIAS=2` gives a causal mask and banded bias indices and times
like the model: 58.8 ms vs 61 at 131072 keys. The random-index mode (`=1`) times every tile on the gather path, 9x
slower.
rocprofv3 kernel trace of one 131072-key call (512 queries): fp_attn 45.5 ms, q8_0->f16 conversion 2 x 2.0 ms, flag
scan 2.2 ms, combine 0.09 ms. fp_attn: 240 VGPRs, 59 KB LDS, 24 waves per workgroup, so one workgroup per WGP (20 on
gfx1151).
- Time follows passes of workgroups over 20 WGPs x keys per split. Splits 1 and 2 cost the same at 32 workgroups;
  3 splits -7% (57.9 -> 53.8 ms). `GRID=2` picks the split count by that model, but at -ub 1024 (64 workgroups) it lands
  on the default 2, so with the deployed ubatch it changes nothing (bit-identical, same speed). It helps -ub 512 only.
- 128-key tiles: not possible as built. K + V tiles at 128 keys with the padded layouts need ~70 KB of LDS (64 KB
  limit), and fitting them means dropping the conflict-free padding.
- A real speedup of fp_attn needs fewer VALU instructions per tile (softmax, rescale, bias) or a register budget
  that fits 2 workgroups per WGP (<=128 VGPRs). That is a rewrite of the kernel's inner loop: 8-12 h, uncertain.

### 4. q8_0 read in the kernel: `GGML_CUDA_FATTN_INKLING_PREFILL_Q8`

The cache is converted while loading, with the same arithmetic as `fp_q8_0_to_f16`, so the result is bit-identical
(KL 0, FLASH_ATTN_EXT 4370/4370). It is slower: 60.9 vs 59.4 ms at 131072, and 56.3 vs ~54.0 together with GRID=2.
The conversion it saves (4 ms) is bandwidth-bound and cheap, while in the kernel it adds VALU to an issue-bound loop
and each query-tile workgroup converts the same keys again (4-8 times).
Tile flags from the band structure: the flag scan is 2.2 ms of a 52 ms call (~4%). Deriving flags without reading
the n_kv x n_q index needs the positions/bucketing in the kernel (a graph-side change); exact sampling is not
possible. Not done.

### Recommendation

Deploy `GGML_CUDA_INKLING_F32_GEMM=2` (+2-4%, KL 0.0008). Leave GRID, Q8 and F32_GEMM=1 off.

### Remaining ideas

1. F32 GEMM closer to its bandwidth floor (wider per-thread tiles or WMMA via f16 split, keeping the router out):
   +1-2%, 2-3 h.
2. Dense q8_0 MMQ tiles for RDNA 3.5 at n=1024 (~20% of a ubatch, ~5x off int8 peak): +5-10%, 4-6 h.
3. fp_attn inner-loop rewrite (fewer VALU per tile, <=128 VGPRs for 2 workgroups per WGP): +15-25% at 128k, 8-12 h,
   uncertain.
4. MoE kernel items from moe/NOTES.md: +5-10%, 6-10 h.

## Round 3: dense q8_0 matmuls (baseline: TABLE_TILED=1, F32_GEMM=2, -ub 1024, as deployed)

MMQ already runs q8_0 on WMMA on RDNA 3.5 and picks J=128 tiles at 1024 tokens. Capping J (`GGML_CUDA_MMQ_J_MAX`,
experiment) helps only the small shapes: attn_sink_proj (24 rows) 135 -> 81 us, attn_rel (384) 191 -> 179 us, about
0.3% of a ubatch. The big shapes are slowest with smaller tiles. At 1024 tokens attn_q/gate (3072x2304) take
1.04 ms = 13.8 TOPS, ~28% of the int8 WMMA peak. Together the dense projections are ~16% of a ubatch.

`GGML_CUDA_INKLING_Q8_DENSE=1` (default off) is the MoE kernel's structure without its IQ4_NL table lookup: the q8_0
bytes are the WMMA weight fragment. 128 rows x 64 tokens per workgroup, 4 waves, one 28 KB LDS buffer refilled from
registers (two workgroups per CU). Eligible: rows % 128, >= 64 columns, no fusion (attn_q, attn_gate, attn_output,
attn_k, attn_v, attn_rel; the 24-row sink projection stays on MMQ).
It is 1.2-1.45x faster than MMQ (us, 512 / 1024 tokens):

| shape (rows x K) | MMQ | dense | 
|---|---|---|
| 3072 x 2304 | 566 / 1039 | 451 / 896 |
| 2304 x 3072 | 530 / 1068 | 430 / 859 |
| 1024 x 2304 | 196 / 398 | 162 / 326 |
| 384 x 2304 | 138 / 192 | 95 / 151 |

Correctness: test-backend-ops MUL_MAT q8_0 131/131, including the model shapes with 64/100/1024 columns. KL vs the
baseline: 0.0040 at 2k (max 0.19), 0.0050 at 8k (max 0.57, top-1 97.8%). A rerun of the baseline gives 0.
PPL is unchanged: 1.873935 vs 1.873909, ln ratio 0.000014 ± 0.0021. This is drift, not an error. The per-block float
accumulation differs from MMQ's at rounding level, and routing amplifies that, as with the router in round 2.
32-token tiles (`GGML_INK_Q8D_BN=32` at build time) were mixed and are not used.

pp2048 tok/s, 3 interleaved rounds, medians (no live-server requests during the runs):

| depth | baseline | Q8_DENSE=1 | gain |
|---|---|---|---|
| 0    | 874 | 922 | +5.4% |
| 8k   | 805 | 840 | +4.3% |
| 32k  | 689 | 724 | +4.9% |
| 128k | 460 | 477 | +3.8% |

What limits it now: as in the MoE kernel, the per-block scaling (convert + fma per accumulator element) shares the
issue port with the WMMAs. Per-128 activation scales would cut it but change the numerics (moe/NOTES.md, "not tried").

Recommendation: deploy `GGML_CUDA_INKLING_Q8_DENSE=1` if george accepts KL ~0.004-0.005 with unchanged PPL. It is at
the top of the stated floor, the same class as every other reordering kernel here. Otherwise keep it off.

## Round 4: the full-attention kernel's tile loop (baseline: TABLE_TILED=1, F32_GEMM=2, -ub 1024, as deployed)

`GGML_CUDA_FATTN_INKLING_PREFILL_V2=1` (default off) runs a second kernel, `fp_attn2`, for whole 128-query tiles. It does
the same arithmetic in the same order as `fp_attn`, so its output is bit-identical; what changes is where the memory
traffic sits in the tile loop. Prototype and ablations: `kernel-research/fa-prefill/fa_prefill4.hip` (`build4.sh`,
`isa4.sh`).

### What the old loop was waiting on

Round 2 read the kernel as short of occupancy (240 VGPRs, one workgroup per WGP). The ISA and a set of timing ablations
say otherwise: the WMMA phases are already minimal (one WMMA and two `ds_load_b128` per step, nothing else), and the
time goes to three waits around them. One call, 131072 keys, 512 queries, standalone harness (ms):

| variant | ms | reading |
|---|---|---|
| `fp_attn` as ported | 54-55 | |
| no WMMA | 36 | the WMMAs themselves are ~18-21 ms |
| K/V loads replaced by register constants (same WMMA work on nonzero data) | 40-42 | the K/V loads cost ~14 ms, |
| K/V read from 16 cache-resident tiles | 52-53 | ...and not because of DRAM |
| no per-tile mask/index row loads | 46.5 | ~8 ms |
| no barriers | 47.5 | ~7 ms (mostly waves waiting for the slowest one) |
| no exp in the softmax | 53-54 | the softmax VALU hides behind the waits |

1. The K prefetch was not a prefetch. `uint4 pk[NKLD]` is meant to hold the next K tile in registers across the tile.
   The kernel is at the 240-VGPR cap LLVM allows a 24-wave workgroup (1536 per SIMD / 6 waves, 24-register granule), so
   LLVM's alloca promotion moved the array into LDS: the group segment is 60416 B, not the 35840 B the source declares
   (768 threads x 32 B), and the code is `global_load_b128; s_waitcnt vmcnt(0); ds_store_b128`, twice per tile on 16 of
   the 24 waves, in front of the WMMAs. Forcing the array into registers in the old loop spills other values to scratch
   instead (68 B per lane) and is slower (56.8 vs 53.7 ms).
2. Every tile read one mask and one index value per query row (`mrow[kbase]`, `irow[kbase]`) to detect a change of the
   per-row bias: two gathers of 16 cache lines per wave and tile out of 134 MB + 268 MB arrays, for values that repeat on
   every far tile.
3. The 55 TFLOPS "fp16 WMMA peak" of the earlier rounds was measured on zero operands. With nonzero data the same
   register-only loop reaches 36-40 TFLOPS (`wmma_peak.hip -DPEAK_RANDOM`); 100.7M WMMAs x 32 cycles take ~21 ms on 80
   SIMDs, i.e. ~1.9 GHz under load. The old kernel was at ~40% of that peak, not 23%.

Two workgroups per WGP is not reachable and would not have helped: 16 queries x 128 dims fix Q (64 VGPRs, f16 WMMA
operands) and O (64, f32) per wave, and once the waits are gone the kernel is limited by SIMD issue, not by idle SIMDs.

### What fp_attn2 does

- Tile loop: S for all 64 keys and the softmax (still two steps of 32 keys), barrier, O for all 64 keys, barrier. The K
  tile is free after the first barrier and the V tile after the second, so the next K tile is loaded at the start of
  the S phase and stored in place after barrier 1, the next V tile is loaded at the start of the O phase and stored
  after barrier 2. The staging registers live for one phase only (K: 8, V: 16, never together), the loads have a whole
  WMMA phase to arrive, and the LDS stays single-buffered (two buffers with the padded layouts would need 71.6 KB).
  The O rescale of each softmax step is kept in front of that step's P.V WMMAs, which is what keeps the result
  identical.
- `fp_flags2` marks a uniform tile whose 16 (mask, index) row values equal those of the previous key tile (class 5);
  the kernel reads the rows only when that bit is missing or the previous tile was not tracked (split start, band
  edge). The far tiles read no mask or index memory at all.
- V^T fragment addresses: the row swizzle `(2*dt + l16/8) % 8` is split into its lane bit and a constant, so all 32
  fragments of a tile share two address registers (the old form needs one per fragment; about a dozen of them were the first
  things to spill). The K/V cache strides are compile-time (f16 `[pos][head][128]`), which removes the 64-bit address
  multiplies of the loads.
- P^T fragment: one `v_perm_b32` per dword on (own halves, partner-lane halves) instead of two selects and four
  shift/mask ops: -3% of the call.

| | fp_attn (long-KV / band variant) | fp_attn2 |
|---|---|---|
| VGPRs | 240 / 240 | 226 / 233 |
| scratch (B per lane) | 16 / 96 | 0 / 0 |
| LDS (B per workgroup) | 60416 | 35840 |
| waves per SIMD, workgroups per WGP | 6, 1 | 6, 1 |

Same ablations on fp_attn2 (131072 keys, 1024 queries, ms): 81-83 as is; no WMMA 54-57 (bound by the K/V loads: 4.3 GB
per call, 8 query tiles x 537 MB, ~78 GB/s) or 23 with cache-resident K/V; cache-resident K/V with WMMA 76.6; no
barriers 76-77; no exp 81. It is now issue-bound: per wave and tile 64 WMMAs (2048 SIMD cycles) plus ~440 other VALU
and 128 LDS reads, at the WMMA clock. 1.65 TFLOP in 80.5 ms is 20.5 TFLOPS, ~53% of the nonzero-data peak.

### Microbench

`test-backend-ops perf -o FLASH_ATTN_EXT`, `FA_PERF_INDEXED_BIAS=2`, q8_0 cache, ms per call including the q8_0 -> f16
conversion and the flag scan, medians of 3 interleaved rounds:

| keys | 512 queries: old | V2 | | 1024 queries: old | V2 | |
|---|---|---|---|---|---|---|
| 1536   | 0.694 | 0.630 | -9%  | 1.233 | 1.088 | -12% |
| 16384  | 7.86  | 6.14  | -22% | 14.61 | 10.98 | -25% |
| 65536  | 28.70 | 23.13 | -19% | 54.57 | 42.98 | -21% |
| 131072 | 58.26 | 46.29 | -21% | 109.47 | 86.56 | -21% |

The kernel alone at 131072 keys x 1024 queries: 109.3 -> 80.5 ms (-26%, harness). Conversion (4.0 ms) and flag scan
(4.3 ms) are unchanged and bandwidth-bound; they are now 10% of a call.

### Correctness

- Harness: against the double-precision reference (rms rel 2.8e-4, as fp_attn), and bit for bit against fp_attn for
  1, 2 and 3 splits, causal and random masks, invalid bins, with and without the band path, 256-1024 queries.
- `test-backend-ops -o FLASH_ATTN_EXT`: 4370/4370 with V2=0 and V2=1. That suite cannot check this path: the CPU backend
  has no indexed bias and reports those cases as not supported. The cases that do are in
  `tests/test-flash-attn-indexed-bias.cpp` (CPU reference with a dense per-head mask): 24 new ones at the model's
  shapes (8 x 3 heads, D 128, the cache in llama_kv_cache's layout, f16 and q8_0, 32-1024 queries, 768-20480 keys,
  random inputs and a model-like causal mask with relative-position indices). All pass with V2=0 and V2=1 (max error
  0.0053 on q8_0, 2e-4 on f16), and `TEST_INDEXED_BIAS_DUMP` shows the two runs' outputs identical byte for byte.
- In model, KL vs the baseline at 2k and 8k (-ub 1024): 0.000000, max 0.000045 / 0.000058, same top-1 100%, every
  printed PPL digit equal to a rerun of the baseline (the run-to-run floor).

### pp2048 (tok/s, -ub 1024, 3 interleaved rounds x 2 reps, medians; the live server logged no request during the runs)

| depth | baseline | PREFILL_V2=1 | gain | rounds (baseline / V2) |
|---|---|---|---|---|
| 0    | 872 | 856 | -1.8% (noise) | 843, 874, 872 / 856, 873, 831 |
| 8k   | 797 | 813 | +2.0% | 766, 797, 799 / 816, 813, 811 |
| 32k  | 692 | 723 | +4.5% | 694, 692, 691 / 689, 724, 723 |
| 128k | 464 | 515 | +11.0% | 465, 464, 436 / 517, 515, 512 |

Below the +15-25% aimed at in round 2. The call is 21% shorter, not the 30-40% that estimate assumed, and at 128k the
attention op is ~39% of a 1024-token ubatch (8 x 109.5 ms of 2.2 s), so -21% of it is ~+9-11%. At depth 0 the two
arms are within the round-to-round spread (the window layers gain 0.15 ms per call, ~0.5% of a ubatch).

### What is left

1. Outside the kernel, not measured yet: at 128k a ubatch spends ~190 ms more outside FLASH_ATTN_EXT than at depth 0.
   `llama_kv_cache::set_input_relative_pos` fills n_kv x n_tokens int32 (537 MB at 131072 x 1024) in a scalar loop into
   a fresh vector and uploads it, every ubatch, and the mask is another 268 MB. A `GGML_CUDA_STEP_TIMING=1` run at 128k
   against the wall time per ubatch would size it; if it is most of the 190 ms it is worth more than anything left
   in the kernel (~8%).
2. Flag scan once per ubatch instead of once per call: the 8 full-attention calls of a ubatch get the same mask and
   index tensors. -3.8 of 86.6 ms per call, ~+2% at 128k. Needs a per-evaluation id in the backend context and a
   cache keyed on the tensor nodes. The scan itself is bandwidth-bound (805 MB in 4.3 ms); a barrier-free
   one-wave-per-tile variant (`fp_flags4w` in the prototype, same flags) is slower, 7.6 ms.
3. Not bit-identical, ~3-5% of a call together: one softmax step per 64-key tile, exp2 with a pre-scaled Q (one VALU
   less per element), the per-row bias folded into the running maximum.
4. One barrier per tile (-7%) needs both tiles double-buffered: 71.6 KB with the padded layouts, 64 KB without them,
   and the unpadded layouts were slower in the first prototype.
5. The q8_0 -> f16 conversion (4 ms per call) stays a separate bandwidth-bound pass; in the kernel it would run once
   per query tile (8x) on the issue-bound path.

Recommendation: deploy `GGML_CUDA_FATTN_INKLING_PREFILL_V2=1`. It is bit-identical, so there is no quality decision
attached. Partial ubatches (not a multiple of 128 queries) keep the old kernel.

## Round 6: where fp_attn2 reads K/V from (baseline: round 4 + Q8_DENSE=1, REL_POS_FAST=1)

Two switches, both default off and both bit-identical: `GGML_CUDA_FATTN_INKLING_PREFILL_V3` (1 or 2) and
`GGML_CUDA_FATTN_INKLING_PREFILL_FLAGS_CACHE=1`. Timing prototype: `kernel-research/fa-prefill/fa_prefill6.hip`
(`build6.sh`).

### Profile of fp_attn2 at 131072 keys x 1024 queries

Timing ablations in the standalone harness (2 splits, ms per call for attention + combine), with a 5 Hz sample of the GPU
clock and package power (`hwmon freq1_input`, `power1_average`). No other GPU load:

| variant | ms | reading |
|---|---|---|
| as is | 70-74 | 22.3-23.7 TFLOPS |
| no LDS reads (which also removes the K/V loads and LDS stores: dead code) | 40.8 | WMMAs + softmax + barriers alone: 40.4 TFLOPS, the nonzero-data WMMA peak |
| ...and no barriers / and no exp | 37.7 / 36.8 | barriers ~3 ms, softmax ~1 ms |
| no K/V global loads (LDS reads kept) | 47.1 | the LDS reads cost ~6 ms |
| K/V read from 16 cache-resident tiles | 63.2 | the K/V loads cost ~16 ms even without DRAM, ~25 ms with it |
| no WMMA | 53.4 | the K/V load path alone (4.3 GB per call, 80 GB/s) |
| no WMMA, no K/V loads | 17.2 | |
| no S WMMAs / no O WMMAs | 69.9 / 73.7 | removing half of the matrix work changes nothing |
| no barriers | 65.8 | |

So the compute side runs at the WMMA peak when it is alone (41 ms), and the call is 30 ms longer because of the K/V
staging path: global loads into registers, then LDS stores. Occupancy (6 waves per SIMD, one workgroup per WGP), LDS
bank conflicts (the padded/swizzled layouts cost 6 ms for 128 `ds_load_b128` per wave and tile), the softmax and the
index/bias gather (no reads on the far tiles since round 4) are not what limits it.

The load path is not bound by DRAM either. A workgroup reads one KV head, and in the cache's `[pos][head][128]` order
(which the q8_0 -> f16 conversion kept) that is 256 B out of every 2048 B: a 64-key tile spans 128 KB and 32 pages for
16 KB of data, per tensor. With the same bytes addressed head-major the load path alone drops from 53.4 to 19.5 ms.

The clock is not the 2.9 GHz of the top state under this load: 1.6-1.7 GHz at 60-67 W. With a model server loaded on the
same GPU (idle, ~55 GB held) the package sat at 54 W, the compute-only variant took 53.8 ms instead of 40.8, and the
whole call 82 ms instead of 72: the kernel is then power-bound, and anything that is not WMMA work is a smaller part
of the call.

### What V3 does

The f16 copy of a q8_0 cache is made by a conversion pass on every call, so its layout is free:

- `V3=1`: `fp_q8_0_to_f16_hm` writes K and V as `[head][pos][128]`; `fp_attn2<.., KVL=1>` only changes its two base
  pointers and the key stride.
- `V3=2`: K the same; `fp_q8_0_to_f16_vt` writes V as `[head][key tile][128 rows][8 chunks of 8 keys]`, which is the
  V^T tile in the kernel's LDS order (before the row swizzle). The V staging becomes a 16-byte copy by all 24 waves
  (1024 `uint4` per tile, 2 loads on the first 8 waves and 1 on the others) instead of 4 loads, 16 byte permutes and
  8 stores on 8 of the waves, and the transposition is done once per call instead of once per query tile. The
  conversion pays for it with 16 scattered loads per output `uint4` instead of 3.

Both leave the values and the order of the arithmetic alone. An f16 cache (`f16_direct`) and partial ubatches are
unchanged.

Harness, attention + combine, ms (same binary family, interleaved, no other GPU load / with the idle model server):

| keys | pos-major (V2) | head-major | head-major + V tiles |
|---|---|---|---|
| 131072 | 71.7, 71.8, 73.0 / 81.9, 82.3, 82.3 | 61.1, 66.1, 66.3 / 75.8, 85.2, 78.5 | 58.9, 63.1, 64.0 / 78.9, 84.9 |
| 32768 (idle GPU only) | 23.2, 22.4 | 22.0, 20.8 | 21.0, 21.9 |

That is -10 to -15% of the kernel at 131072 keys on an idle GPU and about -7% at 32768. Head as the fastest grid
dimension (`FP6_GRID`) gives the pos-major layout most of the same gain (62.8) and adds nothing to the head-major one.

Backend op (`test-backend-ops perf`, `FA_PERF_INDEXED_BIAS=2`, q8_0, 1024 queries, conversion + flags + attention +
combine, medians of 3 interleaved rounds) could only be measured next to the loaded model server, i.e. in the
power-bound regime, and shows next to nothing there:

| keys | V2 | V3=1 | V3=2 |
|---|---|---|---|
| 16384  | 11.12 | 11.19 | 11.13 |
| 65536  | 44.04 | 43.12 | 43.74 |
| 131072 | 88.48 | 87.42 | 87.70 |

Whether the harness gain carries over to the op on an idle GPU, and whether the costlier `V3=2` conversion pays for
itself, is what the solo A/B has to show. Expected at 128k if it does: -8 to -11 ms of ~86 ms per call, 8 calls per
1024-token ubatch of ~1.9 s, so +3 to +5% pp2048; less at 32k.

### FLAGS_CACHE

Round 4's item 2. The flag scan reads the mask and index tensors (805 MB at 131072 x 1024, 4.3 ms, bandwidth-bound) and
its result is the same for every attention layer that gets the same two tensors. With the switch the first call of a
graph evaluation scans into a buffer owned by the backend context and the others reuse it: 7 of 8 scans per ubatch,
~30 ms of ~1.9 s at 128k (+1.5%).

Invalidation, modelled on the Q8_1 activation cache: entries are only looked up while ops are dispatched (direct
evaluation or capture) and every such evaluation starts with all of them invalid; a node that writes into either
tensor drops the entry; lookups on a stream other than 0 are not cached. A hit therefore means that the scan was
enqueued earlier in the same evaluation on the same stream. A captured graph holds the scan kernel in front of the
attention kernels that use it and a replay runs it again on that evaluation's inputs. The four buffers (2 MB each,
allocated on first use) are never moved or freed before the context, since captured graphs keep their addresses; a scan
that does not fit is not cached.

### Correctness

- `tests/test-flash-attn-indexed-bias` (CPU reference with a dense per-head mask) got `TEST_INDEXED_BIAS_REPLAY=<n>`:
  the graph holds the op twice on the same inputs and is computed n more times with the mask and the indices changed
  on the odd rounds and restored on the even ones (direct, capture, then replays of the captured graph). 34 cases x 6
  evaluations x 2 ops, 7 arms (old kernel, V2, V3=1, V3=2, V2 + cache, V3=2 + cache, old kernel + cache): every arm
  passes, the two ops agree in every round, the changed rounds differ from the first, and all 7 dumps (369 MB each)
  are identical byte for byte. 48 of the 96 dispatched calls per arm hit the cache.
- In model (llama-perplexity, -ub 1024, q8_0 cache, c 2048 and c 8192): the logits files written with
  `V3=1 + FLAGS_CACHE` and `V3=2 + FLAGS_CACHE` are byte-identical to the baseline's (as is a second baseline run).

### Not done

- Bigger than this: the kernel is power-bound whenever the GPU is shared, and at the WMMA peak when it is not. What is
  left is work per call. Published kernels get there by reusing each LDS-loaded operand for several WMMAs (rocWMMA's
  `perf_hgemm` uses 64x32 wave tiles); here a wave holds Q (64 VGPRs) and O (64) for 16 queries and has no room for a
  second set. Composable Kernel's FMHA has a gfx11 path, but only its basic pipeline; the double-buffered and
  ping-pong ones are for gfx12.5.
- FlashAttention-3's softmax-under-GEMM overlap has nothing to overlap with: the softmax is ~1 ms of the call.
- Reading the q8_0 cache in the kernel (34 B instead of 64 B per 32 values) puts the conversion on the bound path, once
  per query tile.
