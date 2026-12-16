# MiniCPM5-15B-A2.5B on gfx1151

Model: `minicpm5_moe`, 28 layers (layer 0 with a dense FFN of 8192, layers 1-27 MoE), hidden 2048, 160 routed experts
of 512 with 16 used per token plus one shared expert, sigmoid router with a selection bias and normalized weights
(scale 3.66), gated attention (`attn_gate` 2048 x 4096), 32 query heads over 2 K/V heads of 128, vocabulary 130560.
Q8_0 (14.87 GiB) and Q4_K_M (8.49 GiB: Q4_K, half of `ffn_down_exps` and `attn_v` in Q6_K). The K/V cache is f16,
28 KiB per token. All numbers: gfx1151, llama-bench (median of the repetitions: the first one of a process loads
kernels that the warm-up does not reach and is up to 3x slower) or one batch with `GGML_CUDA_OP_STATS=2`
(synchronized, so the absolute times are inflated). The machine served other models during the measurements: the
arms of a comparison were run interleaved under a lock, and the CPU time that other llama processes used during a
run was recorded (under 1 s in every llama-bench run of the tables but one).

## Floors

- One token: 2.50 B active weights. Attention 27.8 M per layer (q and gate 8.4 M each, output 8.4 M, k and v
  0.5 M each), 17 experts x 3.15 M per MoE layer, the dense FFN of layer 0 50 M, the output head 267 M.
- Prompt: 5.0 GFLOP per token in the matmuls, 2.4 TFLOP for a 512-token batch (experts 1.39, dense 0.9, attention
  0.12 at 512 keys). The kernels that stage their operands through LDS reach 17-20 TFLOPS on this GPU (the
  register-only WMMA loop runs at 43-50), so about 4,000 t/s for a batch that ran every product at that rate. A batch
  also reads every weight of the model whatever its size: 14.9 GB at ~220 GB/s is 68 ms, 18% of a 512-token batch at
  the speed before this series. With 512 tokens an expert sees 51 tokens on average, so the expert matmuls are the
  model's 160 x 3 x 27 weight matrices read for 64-column products.
- Prompt at depth: 32 heads x 512 queries x 16384 keys is 137 GFLOP per layer and batch, 3.8 TFLOP per batch: more
  than the matmuls. A 2.5x drop of the prompt speed at 16k tokens is arithmetic; what the attention kernel reaches of
  the WMMA rate decides the speed there.
- Decode: 2.68 GB per token (Q8_0), 12.2 ms at 220 GB/s, 82 t/s. At 16384 tokens of context the cache adds 0.47 GB.

## Where a 512-token batch went (Q8_0, depth 0, base)

Synchronized, 452 ms per batch: expert `MUL_MAT_ID` 41% (gate and up 2.31 ms per call, down 2.54 ms, 7-7.5 TFLOPS on
MMQ with 16-column tiles), dense `MUL_MAT` 29% (q and gate 1.0 ms, output 0.89 ms, 8-9 TFLOPS), attention 7% at 512
keys and 13% over a 2048-token prompt, the weighted sum of the 16 expert outputs 7.5% (a `MUL` of 67 MB and two
fused add chains: upstream's fused reduction stops at 15 experts), the router matmul in f32 2.7%, the router's
top-k chain (8 ops) 2%.

At 16384 tokens of depth the attention is 60% of the batch: 22.9 ms per call at 16896 keys, 6.2 TFLOPS. The generic
WMMA kernel serves 8 queries x 8 heads per pass over the keys of a K/V head, so a 512-query batch with 32 heads reads
K and V 256 times.

Decode, one token: 775 dispatches, replayed as a HIP graph (0.1 ms to enqueue, 15.5-16.7 ms to drain). The expert
kernels read at 170-190 GB/s and the output head at 217 GB/s. The router's top-k chain and the weighted sum are 11
dispatches per layer.

## What changed

| change | switch | effect |
|---|---|---|
| fused router top-k (sigmoid, bias, top 16 of 160, normalize, scale) | `GGML_CUDA_TOPK_MOE_160=1` | 8 ops -> 1 per layer |
| fused weighted sum of 16 expert outputs | `GGML_CUDA_MOE_REDUCE_WIDE=1` | `MUL` + 2 add chains (1.31 ms at 512 tokens) -> one kernel (0.41-0.51 ms) |
| attention over several queries, 16 query heads per K/V head | `GGML_CUDA_FATTN_GQA_WMMA=1` | 512 queries: 0.89 -> 0.21 ms at 512 keys, 2.85 -> 0.84 ms at 2048, 22.3-23.1 -> 7.0-7.3 ms at 16896 (20 TFLOPS) |
| dense Q8_0 matmuls on the fp16 WMMA (series 19) | `GGML_CUDA_Q8_F16_WMMA=1` | q and gate 1.03 -> 0.56-0.60 ms |
| expert gate and up matmuls on the fp16 WMMA | `GGML_CUDA_Q8_F16_WMMA_ID=1` | op benchmark, uniform routing: 2.07 -> 1.93 ms at 512 tokens, 3.2 -> 2.0-2.6 ms at 1024, 5.7-5.9 -> 3.4-4.8 ms at 2048 |

The first two are on by default since the commit that follows this series (`=0` turns them off); the tables below
were measured while they were opt-in, so "no switch" there means both at `0`.

The first two are upstream's fusions, extended: `topk_moe_cuda` gets an instance for 160 experts, and the matcher
of the weighted reduction hands its node list to `ggml_can_fuse_subgraph_ext`, which has no limit of 31 nodes. With
both on, a decoded token is 532 dispatches instead of 775.

### Attention (`fattn-gqa-wmma.cu`)

One workgroup of 16 waves per (256 / ratio queries, K/V head, K/V split), one wave per (16 queries, query head), for
ratios 4, 8 and 16: a pass over the keys of a K/V head serves 256 query rows. For this model that is 64 passes per
512-query batch instead of 256. The tile loop is the one of the Inkling 2 prefill kernel (`fp_attn2`): per 64-key
tile the scores of all keys, the online softmax in two steps of 32 keys, then the outputs; the next K tile is loaded
during the score WMMAs and the next V tile during the output WMMAs; V is stored transposed with swizzled chunks. Q,
K, V and the probabilities are fp16, the scores and the outputs accumulate in f32. A flag per (16 queries, 64 keys)
says how the mask is read: per element, one value per query, not at all (all zero) or the tile is skipped (all
-inf); the last query tile may be partly filled. 221 VGPRs, no scratch, 35.8 KB of LDS.

`test-backend-ops perf -o FLASH_ATTN_EXT` with `FA_CAUSAL_MASK=1` (the mask of a prompt batch at the end of the
cache), 2 K/V heads x 16, f16 cache, us per call, generic kernel -> this kernel:

| queries | 512 keys | 2048 keys | 16384 keys |
|---|---|---|---|
| 8 | | | 508-670 -> 281-292 |
| 16 | | | 943-987 -> 260-332 |
| 32 | | | 1829-1855 -> 462-505 |
| 64 | | | 3644-4426 -> 883-885 |
| 128 | | | 7212-7234 -> 1722-1725 |
| 317 | | | 13865-14029 -> 4250-4331 |
| 512 | 879-892 -> 210-211 | 2840-2845 -> 839-844 | 22317-23062 -> 6962-7258 (16896 keys) |

One K/V split is as fast as two or four from 64 workgroups on (7.08-7.16 ms with one, 7.01-7.30 ms with four at
16896 keys; four cost 28-38% below 4096 keys), so the keys are split only while the workgroups are fewer than 32.
One-query decode is not taken (82 us at 16384 keys in the generic kernel, 3.3 TFLOPS: bound by the 8.4 MB it reads).

### Expert matmuls (`mmq-f16-wmma.cu`, `mul_mat_id_q8_0_f16`)

The dense kernel of series 19 with the columns of a tile read through the sorted column list: the ids helper sorts
the (token, slot) columns by expert, a one-workgroup kernel cuts every expert's range into tiles of at most 128
columns of equal width, and a workgroup runs 256 rows of one expert against one tile, with the number of 16-column
WMMA tiles known at run time. 214 VGPRs. Taken when K is at least the row count (gate and up, 512 x 2048) and the
experts get 40 columns each on average; the down projection (2048 x 512) stays on MMQ, see below.

## Arithmetic

Mean KLD against the base build with every switch unset (wikitext 100 x 512, code 8 x 4096). The floor is the base
build with a 256-token ubatch against its 512-token ubatch: on this model any change of the arithmetic moves the
logits by that much, because a last-bit difference in a router weight changes which expert is picked for a
near-tied token.

| | Q8_0 wikitext | Q8_0 code | Q4_K_M wikitext | Q4_K_M code |
|---|---|---|---|---|
| floor (256-token ubatch) | 0.00404, same top token 96.8% | 0.00416 | 0.00533 | 0.00559 |
| new build, no switch | 0 (max 6e-5, the resolution of the logit file) | 0 | 0 | 0 |
| the two fusions | 0.00396, 96.8% | 0.00362 | 0.00401 | 0.00421 |
| + `GGML_CUDA_FATTN_GQA_WMMA` | 0.00468, 96.8% | 0.00519 | 0.00464, 96.7% | 0.00594, 97.1% |
| + `GGML_CUDA_Q8_F16_WMMA` (without the attention switch) | 0.00507, 96.5% | 0.00440 | | |
| + `GGML_CUDA_Q8_F16_WMMA_ID` (alone) | 0.00428, 96.9% | 0.00375 | | |
| every switch of the table above | 0.00506, 96.6% | 0.00521, 97.4% | | |

The rows with the expert kernel, but the wikitext number of the last row, were measured while that kernel took
batches from 64 tokens, which includes the 256 output rows of the perplexity tool's last layer; with the rule of 40
columns per expert that call stays on MMQ (wikitext with every switch: 0.00505 before, 0.00506 after). Every
configuration gives the same logits run after run.

Perplexity: Q8_0 9.9105 -> 9.8826 (wikitext) and 3.5038 -> 3.4989 (code) with every switch, Q4_K_M 10.1237 -> 10.1184
and 3.5715 -> 3.5665. The fusions and the attention kernel stay at the floor; the fp16 matmul path sits 25% above it
on wikitext, which is MMQ's 8-bit activations against fp16 ones (series 19 measured the fp16 path closer to f32
activations than MMQ is).

Inkling 2 Mini IQ4_NL (q8_0 cache, its server's switches) and Nanbeige4.3-3B Q8_0 (`GGML_CUDA_Q8_F16_WMMA=1`),
wikitext 100 x 512: the new build reproduces the base build's logits (mean KLD 0, maximum 7e-5).

## Speed

llama-bench, t/s, the median of 5 repetitions per run and one number per interleaved round. "fusions" is
`GGML_CUDA_TOPK_MOE_160=1 GGML_CUDA_MOE_REDUCE_WIDE=1`; "all" adds `GGML_CUDA_FATTN_GQA_WMMA=1`, and for Q8_0
`GGML_CUDA_Q8_F16_WMMA=1 GGML_CUDA_Q8_F16_WMMA_ID=1`. The second base run of every round is the control for the
machine; tg128 is the control for the prompt switches (they do not touch a one-token batch).

| Q8_0, depth 0 | pp512 | pp2048 | tg128 |
|---|---|---|---|
| base | 1589, 1452, 1380 | 1341, 1348, 1260 | 61.3, 62.3, 59.1 |
| base, second run | 1403, 1425, 1402 | 1337, 1344, 1323 | 62.1, 62.2, 61.9 |
| new build, no switch | 1440, 1425, 1371 | 1351, 1344, 1271 | 62.3, 62.4, 59.1 |
| fusions | 1532, 1511, 1462 | 1422, 1422, 1333 | 64.6, 64.7, 64.3 |
| all | 1754, 1866, 1824 | 1834, 1833, 1806 | 64.8, 64.5, 64.2 |
| base, `-ub 2048` | | 1370, 1533 | |
| all, `-ub 2048` | | 2296, 2277 | |

| Q8_0, 16384 tokens of depth (2 repetitions) | pp512 | pp2048 | tg128 |
|---|---|---|---|
| base | 542, 529 | 515, 504 | 53.3, 53.6 |
| fusions | 561, 553 | 532, 529 | 55.2, 55.5 |
| all | 1119, 1129 | 1082, 1081 | 55.2, 55.3 |

| Q4_K_M, depth 0 | pp512 | pp2048 | tg128 |
|---|---|---|---|
| base | 1450, 1605, 1593 | 1399, 1486, 1480 | 83.5, 87.4, 87.8 |
| base, second run | 1556, 1630, 1639 | 1471, 1495, 1491 | 87.7, 87.7, 87.7 |
| new build, no switch | 1491, 1612, 1577 | 1460, 1472, 1489 | 87.3, 87.7, 88.0 |
| fusions | 1688, 1693, 1674 | 1576, 1582, 1584 | 92.7, 92.6, 93.0 |
| fusions + attention | 1831, 1765, 1844 | 1774, 1805, 1802 | 92.6, 92.8, 92.6 |

| Q4_K_M, 16384 tokens of depth (2 repetitions) | pp512 | pp2048 | tg128 |
|---|---|---|---|
| base | 564, 556 | 540, 508 | 71.6, 68.3 |
| fusions + attention | 1098, 1051 | 1074, 982 | 74.6, 71.1 |

What each prompt switch adds for Q8_0 (pp2048, on top of the fusions, three rounds): the attention kernel alone
1573, 1580, 1568; the dense fp16 matmuls alone 1499, 1506, 1495; both 1672, 1694, 1671; with the expert kernel 1844,
1811, 1793. With 2048-token ubatches the expert kernel takes 1827, 1956, 1824 to 2242, 2216, 2153.

Against the floors: decode at 64.5 t/s is 79% of the 82 t/s that the bytes of a token allow (it was 76%). A
512-token batch at 1,830 t/s is 46% of the 4,000 t/s of the staged-WMMA rate, 57% with 2048-token ubatches (base:
34%). At 16384 tokens of depth the attention kernel runs at 20 TFLOPS, about the rate of the matmul kernels.

llama-server, Q8_0, one slot, a 32k context:

- Decode, the model card's non-thinking sampling, 3 prompts x 2 seeds x 600 tokens, two rounds: base 56.8, 57.9 t/s;
  fusions 57.1, 60.1; all 59.6, 60.1.
- Classification-shaped requests (64 inputs of 317 prompt tokens, one output token, prompt cache off), prompt t/s over
  the wall time: base 1167, 1161; fusions 1223, 1189; all 1426, 1340.
- DSpark draft with the fusions on, the same decode set (no draft: 57.1, 60.1): `--spec-draft-n-max 7` with
  `--spec-draft-p-min` 0 / 0.5 / 0.8: 53.5 / 60.7 / 54.0 t/s (accepted share of the drafted tokens 0.31 / 0.65 / 0.89);
  n-max 3: 61.1 / 62.2 / 53.3 (0.51 / 0.73 / 0.91). The confidence head (p-min) repairs a block of 7, and the best
  setting is within 4-6% of no draft.
- 8 slots, 400 tokens per stream, aggregate t/s for 1 / 2 / 4 / 8 streams: no draft 58-62 / 79-87 / 107 / 147; draft
  (n-max 3) 44-52 / 61-69 / 82 / 104; draft with `LLAMA_SERVER_SPEC_MAX_SLOTS=1` 47-52 / 77-84 / 102 / 146.

## What did not pay

- The down projection of the experts (2048 rows of K 512) through the fp16 kernel
  (`GGML_CUDA_Q8_F16_WMMA_ID_ANY_K=1`): 2.29-2.33 -> 2.62-2.80 ms at 512 tokens and 6.4-6.7 -> 9.1-9.7 ms at 2048 in
  the op benchmark. Its workgroups run 16 chunks of K for 256 rows x 64-128 columns of output (the same FLOP as
  gate/up with 4x the output and a quarter of the K), and MMQ's int8 staging costs less per weight byte than the
  conversion to fp16. A conversion of the activations with one wave per column instead of one workgroup did not
  change it.
- The fp16 expert kernel with few columns per expert: every workgroup still reads and converts its expert's
  weights, 178 MB per call, and MMQ is faster (64 tokens: 0.87-0.97 ms against 1.4-1.5 ms; 256 tokens 1.49-1.52
  against 1.60-1.78; equal at 320 tokens, 32 columns per expert). The kernel is taken from 40 columns per expert on
  average; `GGML_CUDA_Q8_F16_WMMA_ID=<n>` sets that.
- More K/V splits in the attention kernel (above).
- The router matmul (160 x 2048, f32, 2.7% of a batch) through the LDS-tiled f32 GEMM of
  `GGML_CUDA_INKLING_F32_GEMM`, which leaves routers out: 190 -> 101 us per call at 512 tokens in the op benchmark,
  mean KLD 0.0040 / 0.0036 (at the floor), and nothing in llama-bench (pp2048 1844, 1811, 1793 without, 1782, 1822,
  1825 with it). Not kept.
- `GGML_CUDA_INKLING_Q8_DENSE=1` on this model: pp512 1265 -> 849 t/s, pp2048 1250 -> 884.
- Fewer launches per decoded token beyond the two fusions: 243 fewer dispatches bought 0.4 ms of a 16 ms token
  (59.5 -> 61.0 t/s), about 1.6 us each, so the 532 that are left are worth less than 1 ms together. The k and v
  projections and the f32 router look launch-bound in a synchronized profile (15 and 35-56 us) and are not: the router
  matmul takes 3.8 us in the op benchmark. The synchronization adds 10-15 us to every op.
- A speculative draft with several slots generating. The DSpark draft of this model (5 layers, block of 7, with its
  Markov head, which the fork does use: `has_markov_context=false` only says that the head reads no recurrent state)
  is accepted for a third to a half of its tokens. The experts make a verify batch cost nearly as much per token as
  a decoded token, so rejected tokens are paid in full; see the server numbers above. `LLAMA_SERVER_SPEC_MAX_SLOTS=1`
  keeps a server with a draft at the no-draft speed while more than one slot generates.

## Left

- The expert matmuls are 54% of a 512-token batch after this series (gate and up 2.0-2.4 ms, down 2.4-2.7 ms per
  call, 7-9 TFLOPS). At 512 tokens their floor is the 178 MB of weights per call (0.8 ms) plus 17 GFLOP at the WMMA
  rate (0.9 ms). A larger ubatch is the lever that exists today (`-ub 2048`: 205 tokens per expert).
- Q4_K and Q6_K weights on the fp16 path: Q4_K_M's dense and expert matmuls run on MMQ.
- The attention kernel reads an f16 cache only, and one-query decode attention at depth is untouched.
- SwiGLU and the router weight in the store of the expert kernels (0.15-0.25 ms and 0.4-0.5 ms per layer at 512
  tokens today).
- Tiny ops of the last layer (one output row) take 3-50 ms each in a synchronized profile of a single prompt:
  they show up once per process (the first repetition of llama-bench ran pp512 at 494 t/s against a median of 1392),
  which points at the first launch of their kernels rather than at a cost per batch. Not traced further.
