# nanbeige-fa: attention over 1..16 queries for grouped heads of any ratio (f16 K/V)

Status: measured in the model for 1..16 queries and for prompt batches; accuracy checked per call against double
precision on operands dumped from the model, and in the model against a near-exact reference kernel. Builds, 222 VGPRs,
no scratch, 35840 B of LDS; `test-backend-ops -o FLASH_ATTN_EXT` 5270/5270 with the switch off, `=1` and `=2`.

## The problem

Nanbeige4.3-3B: 22 layers visited twice (44 attention calls per step), 48 query heads over 8 K/V heads (ratio 6), head
size 128, f16 K/V, a causal mask and no other bias. One call reads 68 MB of K and V at 16k keys, about 0.35 ms at
200 GB/s. Measured per call: 1 query 0.68 ms at 16k keys and 1.64 ms at 33k; 8 queries 1.59 ms and 3.28 ms. Everything
else in an 8-token step is flat at ~48 ms; attention is 144 of 193 ms at 32k.

## Where these calls go without the switch (read from `fattn.cu`, confirmed with `GGML_CUDA_FATTN_TRACE`)

RDNA 3, f16 K/V, head size 128, mask with one head, ratio 6, a cache that is not unified (no `kv_rows`):

| queries | kernel | columns per block | passes over a K/V head |
| --- | --- | --- | --- |
| 1 | tile (`flash_attn_tile<128,128,1,2>`) | 1 query x 2 heads | 3 |
| 2 | tile | 2 x 2 | 3 |
| 3, 4 | tile | 4 x 2 | 3 |
| 5..8 | generic WMMA (`mma_f16_case<128,128,8,2>`) | 8 x 2 | 3 |
| 9..16 | generic WMMA | 16 x 2 | 3 |
| 17+ | generic WMMA | 32 x 2 | 3 per 32 queries |

The kernel per query count (tile for 1..4, generic WMMA from 5) is what the trace prints for batches of 1..9, 12, 16, 17
and 512 tokens; the columns per block are read from the code. With the switch on, 1..16 go to `gq_small`, 17 and 512
stay on the generic WMMA kernel.

- The ratio only enters as its largest power-of-two factor (`ncols2` = 2 for ratio 6), so every kernel walks the
  keys of a K/V head three times.
- The switch from the tile kernel to the WMMA kernel is at `n_q * ncols2 > 8`, i.e. between 4 and 5 queries. A draft
  length of 3 (4 queries) and one of 7 (8 queries) therefore run different kernels.
- `fattn-gqa-wmma.cu` takes ratios 4, 8, 16 and 16+ queries only; `fattn-inkling-smallbatch.cu` is fixed to 24/8
  heads, q8_0/q4_0 and the indexed bias.
- The tile kernel's sparse variant needs `n_kv_max > 0`; the model's graph passes 0.

What the graph sends for two sequences decoded together:

- cache not unified (`--parallel N` given explicitly): ONE op with a stream dimension. Q `[128, n_q, 48, n_seq]`,
  K/V `[128, n_kv, 8, n_seq]`, mask `[n_kv, n_q, 1, n_seq]`, where `n_kv` is the longest sequence padded to 256 and
  the keys past the end of a shorter sequence are masked. The batch is split so that every sequence has the same
  number of tokens in a ubatch; the surplus of the longer draft comes in a second ubatch with one sequence.
- unified cache (`--kv-unified`, or the server's automatic slot count): the op carries `kv_rows` (a cell list per
  sequence) and a mask over the list. With one query per list that is the vec kernel, with more the generic WMMA
  kernel over the listed rows. The new kernel does not take `kv_rows` ops.

## Design (`gq_small` in `fattn-gqa-wmma.cu`, `GGML_CUDA_FATTN_GQA_SMALL=1`)

One design for 1..16 queries; the ratio is a run-time argument (any ratio with `ratio * queries per tile <= 256`).

- The tile loop is `gq_attn`'s (64-key tiles; K rows and V transposed staged in LDS by all 16 waves of the workgroup,
  the next K tile loaded during the S WMMAs and the next V tile during the O WMMAs; S and O in f32, Q/K/V/P fp16;
  online softmax in 2 steps of 32 keys; split K + combine). 35.8 KB of LDS.
- A workgroup is (query tile, K/V split, K/V head). Its columns are `column = head * queries + query`, packed 16 to a
  wave: ratio 6 gives 6 columns for 1 query (1 wave), 24 for 4 (2 waves), 48 for 8 (3 waves), 96 for 16 (6 waves).
  Only those waves run the WMMAs and the softmax; the others only load tiles. So every K/V row is read once per
  K/V head for all query heads and all queries, and the arithmetic grows with the columns, not with a fixed 16 waves.
- Mask: a flag per (key tile, query tile) from a small kernel: skip (all -inf: the tile is neither loaded nor
  computed, which is what the masked tail of a shorter sequence needs), all zero, one value per query, or per element
  (the causal corner and interleaved sequences). The flag is read with `readfirstlane`, so the key loop and its
  barriers are scalar control flow; the loop ends at the split's last tile whatever the flags hold.
- Sequences with their own stream are run one after the other with the same partial buffers.
- More than 16 queries (`GGML_CUDA_FATTN_GQA_SMALL=2`): the same kernel with query tiles. For ratio 6 a tile is 32
  queries on 12 waves. See 'Prompt path' below.

Does 1 query need another design? Not by the arithmetic: 6 columns are one wave of WMMAs, about 1/20 of the time of
the K/V read (estimate). Whether the staged loads reach the bandwidth floor at 1 query is the first thing to measure;
if they do not, the alternative is the direct one-wave-per-K/V-head form of `fattn-inkling.cu` with f16 rows (no LDS
stage, 6 dot products per key in VALU).

Estimate made before the first run: the floor is 0.35 ms per call at 16k keys; WMMA work at ~20 TFLOPS adds about
0.05 / 0.16 / 0.32 ms for 1 / 8 / 16 queries when it does not overlap the loads at all.

## Results (2026-12-24, Nanbeige4.3-3B Q8_0, f16 K/V, three interleaved rounds off / on)

One attention call, us, from the per-op profile (`GGML_CUDA_OP_STATS=2`, 44 calls per step; rounds 1 / 2 / 3):

| keys | queries | off | on |
| --- | --- | --- | --- |
| 768 | 1 | 49 / 47 / 48 | 39 / 38 / 38 |
| 768 | 4 | 61 / 51 / 54 | 48 / 43 / 42 |
| 768 | 8 | 119 / 106 / 107 | 47 / 45 / 46 |
| 4352 | 1 | 183 / 173 / 174 | 106 / 102 / 103 |
| 4352 | 4 | 200 / 188 / 193 | 109 / 109 / 108 |
| 4352 | 8 | 384 / 368 / 376 | 107 / 110 / 107 |
| 16640 | 1 | 685 / 746 / 686 | 328 / 325 / 339 |
| 16640 | 4 | 655 / 651 / 660 | 335 / 334 / 332 |
| 16640 | 8 | 1644 / 1587 / 1576 | 334 / 339 / 337 |
| 33024 | 1 | 1641 / 1632 / 1650 | 626 / 624 / 630 |
| 33024 | 4 | 1339 / 1372 / 1325 | 632 / 686 / 630 |
| 33024 | 8 | 3363 / 3320 / 3273 | 634 / 639 / 647 |

(The key counts are the depth plus the batch, padded to 256.) 16640 keys are
68 MB of K and V: 0.33 ms is ~205 GB/s, the streaming rate of this machine. The call no longer depends on the query
count up to 8: the arithmetic hides behind the loads.

A step of the model, ms (llama-bench, median of 8 repetitions; rounds 1 / 2 / 3; 1 token = tg8):

| depth | tokens | off | on |
| --- | --- | --- | --- |
| 0 | 1 | 35.0 / 49.8* / 35.2 | 40.5* / 34.8 / 35.3 |
| 0 | 4 | 38.5 / 58.1* / 37.3 | 68.4* / 36.3 / 37.1 |
| 0 | 8 | 44.8 / 111.0* / 45.3 | 116.1* / 40.4 / 42.9 |
| 4096 | 1 | 42.0 / 42.2 / 42.0 | 38.8 / 38.9 / 38.9 |
| 4096 | 4 | 44.3 / 45.0 / 44.7 | 41.2 / 42.0 / 40.4 |
| 4096 | 8 | 58.9 / 58.8 / 58.0 | 46.1 / 46.2 / 45.8 |
| 16384 | 1 | 64.5 / 64.5 / 64.9 | 49.0 / 51.8 / 51.8 |
| 16384 | 4 | 64.9 / 64.8 / 65.1 | 51.9 / 54.1 / 53.6 |
| 16384 | 8 | 112.5 / 113.5 / 111.9 | 56.5 / 59.1 / 58.3 |
| 32768 | 1 | 106.4 / 106.4 / 106.4 | 63.3 / 62.9 / 63.3 |
| 32768 | 4 | 95.9 / 95.5 / 96.2 | 64.1 / 64.4 / 63.7 |
| 32768 | 8 | 191.4 / 189.6 / 191.4 | 69.7 / 70.4 / 70.5 |

`*`: another process used 11 to 15 s of CPU during the run (one run in each arm); disturbed, kept for the record.
Depth 0 again, 80 repetitions per run (30 s), tokens/s off / on by round: 4 tokens 110.3 / 105.4 / 106.1 against
105.3 / 106.5 / 106.6; 8 tokens 176.3 / 176.9 / 177.7 against 187.0 / 185.7 / 186.9; 1 token 28.4 / 28.4 / 28.4 against
28.3 / 28.4 / 26.9 (the GPU clock averaged 2154-2178 MHz and the package 53 W in all six runs). So at depth 0: 8 tokens
+5%, 1 and 4 tokens equal, one round of 1 token 5% low without a visible cause.
Control (512-token prompt at depth 0, which the switch does not touch), tokens/s: off 1047.5 / 1057.3 / 1074.0, on
1047.0 / 1026.1 / 1025.0: the noise of the method is about 3 to 5%.

llama-server, 2 slots with a K/V stream each, a draft model with drafts of 7, 200 tokens per request, tokens/s per
request (rounds 1 / 2 / 3; outputs differ between the arms, as with any change of arithmetic):

| context x requests | off | on |
| --- | --- | --- |
| 1k x 1 | 39.3 / 39.6 / 39.9 | 39.9 / 37.6 / 40.1 |
| 1k x 2 | 31.9, 28.9 / 32.1, 31.1 / 31.9, 28.9 | 34.3, 31.6 / 32.0, 31.2 / 33.7, 32.9 |
| 16k x 1 | 17.6 / 17.6 / 17.0 | 33.3 / 33.3 / 33.4 |
| 16k x 2 | 12.1, 10.7 / 12.0, 11.7 / 9.9, 9.9 | 30.1, 25.2 / 30.1, 25.4 / 28.9, 24.3 |
| 32k x 1 | 11.5 / 11.9 / 11.9 | 28.5 / 28.4 / 28.5 |
| 32k x 2 | 6.6, 6.1 / 5.6, 5.4 / 6.1, 5.9 | 17.1, 15.9 / 17.0, 15.8 / 16.9, 15.8 |

The trace of such a run shows the two-request batches as ops with a sequence dimension of 2 and 1..8 queries, taken
by `gq_small` (without the switch: tile for 1..4 queries, generic WMMA for 5..8).

## First measurements (one round each), which set the split count

### The split count decides it

Same build, 1 token / 8 tokens, ms per step, K/V splits forced (8 K/V heads, so workgroups = 8 x splits):

| splits (workgroups) | 16k: 1 token | 16k: 8 tokens | 32k: 1 token | 32k: 8 tokens |
| --- | --- | --- | --- | --- |
| 1 (8) | 61.7 | 68.4 | 87.0 | 93.7 |
| 2 (16) | 48.8 | 56.2 | 62.9 | 69.3 |
| 3 (24) | 58.8 | 65.6 | 82.0 | 88.9 |
| 4 (32) | 59.9 | 66.7 | 84.0 | 90.4 |
| 8 (64) | 74.1 | 83.3 | 104.2 | 112.5 |

- 16 workgroups is the optimum and 24 is already much worse. gfx1151 has 20 workgroup processors; a workgroup of 16
  waves at 222 VGPRs takes one of them whole (the register file holds 6 such waves per SIMD, 24 per processor: see
  `kernel-research/prefill/NOTES.md`). So: at most one workgroup per processor in flight, and no queue behind them.
  Why a queue of waiting workgroups slows the running ones down this much is not understood (see open questions).
- It is not the memory regions: splits that interleave their key tiles (split s takes tiles s, s + n, ...; every
  workgroup walks the same pages) measured the same as contiguous splits at 2, 4 and 8 splits (20.4 / 16.0 / 13.5
  tokens/s against 20.3 / 16.7 / 13.5). That variant is not kept.
- The op harness (`test-backend-ops perf`, 16384 keys, 1 query) orders the split counts the same way (817 / 571 / 1125 /
  1581 / 2363 / 3651 / 4413 us for 1 / 2 / 4 / 8 / 16 / 32 / 64 splits) but its absolute times are 2 to 3 times those
  in the model for both the old and the new kernel; they are not used here.
- Timing-only ablations in the harness at 8 splits, 16384 keys, 1 query: all 1581 us; without the WMMA/softmax work
  1689; with every load from one cache-resident tile 283; with neither 116. The time is the K/V loads from memory,
  the arithmetic hides behind them.
- Default now: `splits = 16 / (query tiles x K/V heads)`, at least 1, at least 4 key tiles per split.
  `gq_attn` (the 16+ query kernel of ratios 4/8/16) still splits up to 32 workgroups; not re-examined.

## Accuracy

### Per call, against double precision, on operands from the model

`GGML_CUDA_FATTN_DUMP` writes Q, K, V, the mask and the result of chosen attention ops; the same op is then evaluated
in double from those operands. Code text, c8192, the calls of one batch near 8000 keys, 11 of the 44 calls each
(relative L2 error over the op: min / median / max; worst single query):

| queries | generic kernel | its error | new kernel |
| --- | --- | --- | --- |
| 1 | tile | 3.9e-4 / 1.3e-3 / 1.9e-3; 1.9e-3 | 1.4e-4 / 4.3e-4 / 7.5e-4; 7.5e-4 |
| 2 | tile | 1.0e-3 / 2.4e-3 / 4.7e-3; 8.8e-3 | 1.6e-4 / 4.2e-4 / 7.0e-4; 7.1e-4 |
| 4 | tile | 1.3e-3 / 3.2e-3 / 6.7e-3; 1.1e-2 | 1.6e-4 / 4.1e-4 / 6.0e-4; 7.1e-4 |
| 5 | generic WMMA | 5.8e-4 / 1.6e-3 / 2.7e-3; 4.4e-3 | 1.6e-4 / 4.5e-4 / 6.1e-4; 8.8e-4 |
| 8 | generic WMMA | 5.3e-4 / 1.5e-3 / 2.4e-3; 4.3e-3 | 1.5e-4 / 4.8e-4 / 7.5e-4; 1.4e-3 |
| 512 (7680 keys) | generic WMMA | 7.9e-3 / 1.3e-2 / 2.2e-2; 9.3e-2 | 1.5e-4 / 4.4e-4 / 6.2e-4; 1.5e-3 |

- The new kernel's error is that of rounding the scaled Q to fp16 and nothing else: evaluating in double with only Q
  rounded gives the same numbers call by call (median 4.4e-4). Rounding P to fp16 as well adds nothing visible, and a
  variant that scaled P by 2^15 against fp16 subnormals changed neither these numbers nor the logits; it is not kept.
- The generic kernels are 3 to 8 times farther from the exact result at 1..8 queries and 20 to 50 times at 512 queries,
  where a query can be 9% off. (The generic WMMA kernel accumulates the P V sums in fp16.)
- The reference kernel (`GGML_CUDA_FATTN_REF=1`: Q and K in double sums, softmax and P V sums in double, S and P held
  as f32) is 3e-6 to 4e-6 from the double evaluation on 5 of 6 calls checked and 2.7e-5 on one.

### In the model, against the reference kernel

`llama-perplexity`, 8 chunks, base = the reference kernel in 512-token batches (same K/V cache, same other ops).
PPL; mean KLD against the reference; same top token:

| text, context | reference | new, 512-token batches | generic, 512 | no flash attention, 512 | new, batches of 8 | generic, batches of 8 |
| --- | --- | --- | --- | --- | --- | --- |
| code, c2048 | 8.0604 | 8.0602; 0.0153 +- 0.0018; 97.47% | 8.0007; 0.0183 +- 0.0022; 97.20% | 8.0075; 0.0215 +- 0.0024; 96.76% | 8.0341; 0.0167 +- 0.0020; 97.45% | 8.0485; 0.0167 +- 0.0021; 97.39% |
| wikitext, c2048 | 29.66 | 29.79; 0.0118 +- 0.0018; 97.28% | 29.61; 0.0135 +- 0.0022; 97.04% | 29.68; 0.0169 +- 0.0025; 97.01% | 29.82; 0.0125 +- 0.0021; 97.29% | 29.68; 0.0129 +- 0.0024; 97.09% |
| code, c8192 | 5.3636 | 5.3601; 0.0244 +- 0.0018; 97.58% | 5.2787; 0.0423 +- 0.0023; 96.70% | 5.3194; 0.0448 +- 0.0024; 96.49% | 5.3694; 0.0262 +- 0.0019; 97.59% | 5.3563; 0.0263 +- 0.0018; 97.44% |
| wikitext, c8192 | 50.93 | 51.06; 0.0267 +- 0.0019; 96.66% | 49.37; 0.0463 +- 0.0025; 95.08% | 49.54; 0.0525 +- 0.0028; 94.87% | 50.91; 0.0304 +- 0.0021; 96.53% | 50.83; 0.0277 +- 0.0020; 96.55% |

- At c8192 the reference lands on the new kernel's PPL on both texts. The generic prompt kernel and the path without
  flash attention read 1.5 to 3% lower and are about twice as far from the reference in KLD: their lower PPL is a side
  effect of their rounding, not a better model. Without flash attention is not a reference.
- At c2048, and in batches of 8 at both sizes, the new and the generic kernels are equally close to the reference
  within the error bars (wikitext c2048: the new kernel's PPL is 0.4% above the reference, the generic one's 0.2% below).
- Even the most exact kernel is 0.012 to 0.027 from the reference: on this model a rounding difference of 4e-4 per
  attention call already moves the logits by that much (max KLD 9 to 20 in every run). A KLD budget of 0.005 has no
  meaning here; compare kernels by their distance to the reference.

Earlier comparisons, kept for the record, used the generic kernel as the base and so measured the distance between
two kernels: batches of 8, new against generic 0.0213 (c2048) and 0.0406 (c8192, where PPL read 9.875 against 9.788
on 3 chunks), with generic-against-generic at another batch size 0.0195 to 0.0226 and 0.0464; batches of 1 (6 chunks)
0.0211; 512-token batches 0.0187 (c2048) and 0.0700 (c8192, PPL 9.844 against 9.555 on 3 chunks), where changing only
the ubatch size gives exactly 0. Those PPL gaps are the generic kernels' errors, as the table above shows.
The switch off against the build this branch starts from: mean KLD 0, max 5.6e-5 (the stored-logit precision).

## Prompt path (`GGML_CUDA_FATTN_GQA_SMALL=2`: 17 queries and more)

tokens/s, three interleaved rounds off / on (median of 5 repetitions per run):

| depth | batch | off | on |
| --- | --- | --- | --- |
| 0 | 200 | 962 / 962 / 968 | 1047 / 1008 / 990 |
| 0 | 512 | 1040 / 1046 / 1032 | 1122 / 1156 / 1149 |
| 0 | 2048 | 922 / 917 / 900 | 1096 / 1096 / 1095 |
| 4096 | 200 | 556 / 560* / 572 | 860 / 829 / 853 |
| 4096 | 512 | 612 / 595* / 605 | 905 / 855 / 911 |
| 4096 | 2048 | 560 / 530* / 558 | 890 / 830 / 887 |
| 16384 | 200 | 241 / 241* / 241 | 558 / 535 / 557 |
| 16384 | 512 | 260 / 254* / 258 | 575 / 574 / 586 |
| 16384 | 2048 | 250 / 244* / 247 | 566 / 568 / 566 |
| 32768 | 200 | 131 / 133 / 134 | 381 / 384 / 384 |
| 32768 | 512 | 137 / 138 / 142 | 391 / 390 / 384 |
| 32768 | 2048 | 135 / 130 / 138 | 387 / 387 / 387 |

`*`: another process used about 9 s of CPU during the round-2 "off" runs at 4096 and 16384.

- Batches of 32 / 64 / 128 / 256 / 512 at depth 0 (40 repetitions, 3 rounds, GPU clock ~1950 MHz and 53 W in all):
  off 574 / 766 / 831 / 966 / 1024, on 632 / 840 / 873 / 1019 / 1121 tokens/s (medians of the rounds). At depths 256 to
  4096 the gain grows from 8-17% to 39-73% (2 rounds). No key count was found below which the kernel loses, so
  `GGML_CUDA_FATTN_GQA_SMALL_PROMPT_MIN_KV` stays at 64. A first look with 4 repetitions had shown pp512 at depth 0
  slower (1274 against 1164); that "off" value was an outlier of a too short run.
- The split count: 512 queries are 128 workgroups before any split; forcing 2 or 4 splits changes nothing or loses 1-5%.

## Open questions

1. Why more workgroups than workgroup processors are slower than fewer, and whether 17..20 would beat 16 (8 K/V heads
   only allow multiples of 8).
2. Two sequences run as two launches in a row; one launch with both was not tried.
3. The remaining error is Q rounded to fp16. Splitting Q into two fp16 parts would remove it at twice the S WMMAs; not tried.
4. The AMD RDNA3 ISA guide could not be fetched from this machine (the vendor's page redirects to a script-driven
   portal, the mirror answers with a script challenge); the WMMA operand layout and the LDS/register limits used
   here are those probed and recorded in `fa-smallbatch/NOTES.md` and `prefill/NOTES.md`.

## Prior art (brief)

- vLLM has a decode / draft-verify attention kernel for one AMD GPU family with the same scope (ratio 8, head size 64,
  1..8 queries per request, FP8 cache, bf16 products, split grid sized to the compute units):
  https://docs.vllm.ai/en/latest/api/vllm/v1/attention/ops/rocm_gqa_verify/ (no numbers on the page).
- "Hardware-Efficient Attention for Fast Decoding" (arXiv 2505.21487): decoding is bound by loading the KV cache, so
  do more arithmetic per byte loaded; its kernel is up to 2x faster than FlashMLA when the query length exceeds one.
  Read: abstract only.
