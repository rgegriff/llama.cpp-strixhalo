# NemoChonk Nano (95B, 6.7B active) on gfx1151

Model: `nemochonk`, 40 trunk layers plus one MTP block. 32 layers mix with a recurrent GDP block (24 groups, state
128, 3 Householder updates per token), 8 with attention (16 query heads over 1 K/V head of 256, an indexer with a
top-k of 2048 keys). 28 layers have a MoE FFN (512 experts of 4096 in a latent of 768, 10 used, one shared expert of
4096, sigmoid router with a bias), 4 a dense FFN of 12288, 8 none. Hidden 3072, vocabulary 262144. The residual is
three streams (static hyper-connections): every block reads a weighted sum of the streams and writes back through a
3 x 3 mix plus a 3 x 1 write, 101 reads and 72 writes per token. File: experts MXFP4, everything else Q8_0, router
and hyper-connection weights F32. All numbers: gfx1151, llama-bench (`-fa 1`, `-ub 512`, 3 repetitions) or
llama-server, the GPU otherwise idle unless a row says so.

## Bytes and floors

Tensor bytes by group (MiB), and what one decoded token reads:

| group | file | per token |
|---|---|---|
| experts, MXFP4 (28 x 2 x 512 x 768 x 4096) | 45696 | 892 (10 of 512) |
| GDP q/k/v 3072 x (3072 + 9216 + 4608), gate, output, Q8_0 (32 layers) | 1989 | 1989 |
| shared experts 3072 x 4096 x 2, Q8_0 | 714 | 714 |
| attention q/k/v/output of the 8 attention layers, Q8_0 | 217 | 217 |
| dense FFN 3072 x 12288 x 2 (4 layers), Q8_0 | 306 | 306 |
| latent down / up 3072 x 768, indexer, beta / alpha, Q8_0 | 160 | 160 |
| router 3072 x 512, F32 | 168 | 168 |
| output head 3072 x 262144, Q8_0 | 816 | 816 |
| token embeddings, Q8_0 (host) | 816 | one row |

- Decode: 5.26 GiB = 5.65 GB per token. At 210-237 GB/s that is 37-42 t/s; measured 29.0 (tg128), so the step runs at
  70-78% of that roof. 80% of the bytes are the dense Q8_0 tensors and the output head: fewer bytes there is the
  only large lever for decode (see "Smaller dense tensors").
- Prompt: 13.4 GFLOP per token, 2,700-3,000 t/s if every product ran at 36-40 TFLOPS. That number is not reachable
  at 512 tokens per batch for another reason: 512 tokens x 10 experts are 5120 columns over 512 experts, so a batch
  touches nearly every expert with about 10 columns each and reads all 47.9 GB of expert weights. At ~220 GB/s that is
  0.22 s per batch, 2,300 t/s before any arithmetic. Upstream's MMQ takes 5.8 ms (up) and 6.0-6.2 ms (down) per call
  at 512 tokens, 856 MB each: 140-150 GB/s. The expert matmuls of a 512-token batch are bound by memory, not by the
  WMMA rate.

## Where the time goes

The audition's profile (upstream 18e1bd7e5 with a synchronizing per-op timer) gave, for a 512-token batch: experts
32%, hyper-connection matmuls 11.8%, `CONCAT` 7.6%, dense Q8_0 23%, GDN 7.7%, router 2.4%. The op benchmark at the
same shapes (`test-backend-ops perf`, this tree, us per call) agrees for the large ops and not for the small ones,
which the synchronization inflates:

| op | 1 token | 512 tokens | 2048 tokens |
|---|---|---|---|
| hyper-connection read `[1 x 3] x [3 x n_embd*n]` | 2.8 | 433-443 | |
| mix `[3 x 3]` | 2.9 | 464-471 | |
| write `[3 x 1]` | 2.7 | 377-378 | |
| experts up 768 -> 4096 (MMQ) | 77-81 | 5810-5890 | 12260-12370 |
| experts down 4096 -> 768 (MMQ) | 58-61 | 6020-6180 | 14720-14790 |
| GDP k 9216 x 3072 (MMQ) | 64 | 1820-1850 | 7160-7900 |
| GDP v 4608 x 3072 | 32 | 880-895 | 3700-3990 |
| dense FFN 12288 x 3072 / 3072 x 12288 | 180-185 | 2360-2850 | 9130-11050 |
| router 512 x 3072, f32 (BLAS) | 12 | 836-853 | 3490-3570 |
| `CONCAT` of q/k/v along dim 0 (49 MB / 68 MB) | 2.3-2.8 | 253 / 362 | 1072 / 1435 |

A synchronized profile of this tree with the tiny switch (`GGML_CUDA_OP_STATS=2`, 813 ms per 512-token batch
against ~830 ms unsynchronized): experts 285 ms (down 5.4 ms per call with its activation rescaling, up 4.8 ms),
GDN 57, GDP k 51, the f32 router 32, GDP v 29, `RELU` and the expert weighting 23 + 21, `CONCAT` 20, `ADD` 19, GDP
gate 16, `PAD` 15, the three hyper-connection shapes 26 together. One such profile came out at 1052 ms with the GDP v
and gate projections and `PAD` at three times these numbers; the repeat did not show it, and neither does the op
benchmark. A single profile of this model is not evidence.

A decoded token, warm, synchronized and without HIP graphs (47.6 ms; 34.5 ms unsynchronized): the dense Q8_0
matrix-vector products 20 ms, the experts 5.8, the output head 3.7, the router 1.5, and about 1000 small dispatches
at the 11.5-13 us a synchronized launch costs. The products read at 219 GB/s for the output head, 198 for the 29 MB
GDP k, 165-175 for the 10-13 MB matrices and 150-175 for the experts. So the token is about 85% weight bytes at
150-220 GB/s and about 12% small launches (1709 dispatches per token). What is left for decode in kernels is the
read rate of the mid-size matrix-vector products and fewer launches (a fused hyper-connection write would remove 144
of them); neither was attempted.

- The dense Q8_0 matmuls already run at 15-16 TFLOPS on upstream's MMQ (9216 x 3072 x 512 in 1.83 ms). On the
  previous base the same kernel reached 8-9 (MiniCPM5 notes); Nanbeige4.3-3B went from 834 to 1054 t/s (pp512) with
  no switch by the rebase alone.
- One token: the three hyper-connection shapes cost 2.7-2.9 us each in the op benchmark, not the 36 us the
  synchronized profile showed. 245 of them are 0.7 ms of a 34.5 ms token. There is no launch-bound 17% to win in
  decode.
- The expert matmuls scale with the batch: 2048 tokens cost 2.1-2.4x the time of 512 (40 columns per expert instead of
  10), so a 2048-token ubatch spends 43% less per token on the experts.

## What changed

`GGML_CUDA_F32_TINY=1` (`mmf-tiny.cu`, default off): f32 matmuls with at most 4 values per row and at most 4 rows run
as one elementwise kernel, one thread per column, the sum in k order with fused multiply-adds. Without it the read
goes to the matrix-vector kernel with 1.57M rows of 3 values (one wave per row) and the mix and the write to BLAS.

| shape, 1572864 columns (512 tokens) | default | tiny |
|---|---|---|
| read 1 x 3 | 433-443 us | 37-40 us |
| mix 3 x 3 | 464-471 us | 163-167 us |
| write 3 x 1 | 377-378 us | 40-43 us |
| per 512-token batch (101 reads, 72 mixes, 72 writes) | 105 ms | 19 ms |

3072 columns (one token): 2.7-3.0 -> 1.9-2.0 us.

## Arithmetic

Mean KLD against upstream 18e1bd7e5 (wikitext 20 x 512, code 2 x 4096; the logit file resolves 6e-5). This model's
floor is zero: a 256-token ubatch instead of a 512-token one reproduces the logits on both texts (and on a Hindi /
Marathi sample), unlike MiniCPM5 (0.004) or Qwen4 (0.008-0.02). So any number above zero here is the change and
nothing else.

| | wikitext | same top token | code | same top token |
|---|---|---|---|---|
| this tree, no switch | 0 (max 6e-5) | 100% | 0 (max 6e-5) | 100% |
| 256-token ubatch (either build) | 0 | 100% | 0 | 100% |
| `GGML_CUDA_F32_TINY=1` | 0 (max 6e-5) | 100% | 0 (max 6e-5) | 100% |
| + `GGML_CUDA_INKLING_F32_GEMM=2` | 0.00159 (max 0.055) | 98.2% | 0.00209 | 98.2% |
| `GGML_CUDA_F32_TINY=1 GGML_CUDA_Q8_F16_WMMA=1` | 0.00149 (max 0.16) | 98.2% | 0.00190 | 98.0% |
| all three | 0.00157 (max 0.45) | 98.2% | 0.00192 | 98.2% |

(The tiny switch alone also gives 0 on the Hindi / Marathi sample, maximum 5e-5, same top token 100%.) The tiny
kernel changes the order of a three-term sum and uses fused multiply-adds, which moves last bits of the
streams; nothing of it is left at the resolution of the logit file. The f32 router GEMM and the fp16 matmuls each
move the logits by 0.0015-0.002, the size of one expert picked differently now and then.

## Speed

llama-bench, t/s, the GPU otherwise idle, upstream 18e1bd7e5 (`base`) interleaved with this tree. Rounds that ran
while another service of the machine used the GPU (30% low on every arm including the control) are left out. Four
clean rounds of base, this tree and the tiny switch (median, then the rounds):

| | pp512 | pp2048 | tg128 |
|---|---|---|---|
| base | 550 (526, 557, 575, 543) | 532 (515, 531, 550, 534) | 29.0 (28.9, 29.3, 29.2, 28.8) |
| this tree, no switch | 593 (605, 582, 587, 599) | 556 (555, 556, 557, 559) | 28.6 (29.1, 28.2, 29.1, 28.1) |
| `GGML_CUDA_F32_TINY=1` | 684 (662, 632, 710, 705) | 610 (612, 608, 607, 613) | 29.3 (29.1, 29.3, 29.2, 29.3) |

Earlier rounds of the same three arms agree (base 531, 507; tree 553, 571; tiny 611, 618, 622 on pp2048). The other
switches, two or three clean rounds each, pp2048: tiny + `GGML_CUDA_INKLING_F32_GEMM=2` 602, 622, 624, 629; all three
646, 638; tiny + `GGML_CUDA_Q8_F16_WMMA=1` 614.

At 16384 tokens of depth (two interleaved rounds, 2 repetitions) and with a 2048-token ubatch (one round):

| | pp512 @ 16384 | pp2048 @ 16384 | tg128 @ 16384 | pp2048, `-ub 2048` | pp8192, `-ub 2048` | pp8192, `-ub 512` |
|---|---|---|---|---|---|---|
| base | 422, 421 | 414, 414 | 27.5, 27.6 | 501 | 482 | |
| tiny + f32 GEMM | 476, 478 | 450, 469 | 27.8, 27.6 | 595-603 | 559 | 557 |
| all three | | | | 591 | 568 | |

pp512 has a slow first repetition in every arm (the +- is 25-50), pp2048 is the steadier number. The tree without a
switch is 4.5% above upstream on pp2048 (the fork's default-on paths); the tiny kernel adds 10%: 532 -> 610, +15% over
upstream, and +24% on pp512. The other two switches are inside the spread of the rounds. At 16384 tokens of depth
the gain is 9-13%. A 2048-token ubatch is not faster (595-603 against 607-613 for 2048 tokens, 559 against 557 for
8192): what the experts gain, the stream buffers of 75 MB lose.

Decode is unchanged by all of it (a decoded token is 1709 dispatches with and without the switch; tg128 28.8-29.3; llama-server, one stream, 27.5 t/s with the switches against
27.4 in the audition). The step is at 70-78% of the bandwidth roof and the small ops are not where the rest is.

## MTP

llama-server, 4 slots of 32768, low effort, three prompts of 1500 tokens, then 1, 2 and 4 concurrent streams of 400
tokens (aggregate t/s). `--spec-type draft-mtp`, the MTP block of the same file.

| | one request | acceptance | 1 stream | 2 streams | 4 streams |
|---|---|---|---|---|---|
| no draft | 27.5 | | 26.1-27.2 | 43.6-45.9 | 68.6-69.4 |
| `--spec-draft-n-max 1` | 37.7 | 0.73 | 32.7 | 53.8 | 69.7 |
| `--spec-draft-n-max 2` | 38.6 | 0.61 | 34.0 | 47.2 | 59.1 |
| `--spec-draft-n-max 3` | 38.4 | 0.50 | 26.2 | 44.5 | 52.6 |
| n-max 1 + `LLAMA_SERVER_SPEC_MAX_SLOTS=1` | 36.9 | 0.73 | 26.1 | 43.1 | 66.0 |

One draft token is the setting: +37% for one request, +17-23% with two streams, even with four. Two and three
tokens are the same for one request and lose 15-25% with four streams, where every rejected draft is a column in
the expert matmuls of the other streams' batch. The slot limit only removes the gain.

## Smaller dense tensors

Decode reads 5.26 GiB per token, 80% of it Q8_0. Three files were made with `llama-quantize --allow-requantize`
from the MXFP4-Q8_0 file (there is no higher-precision source at hand, so the Q8_0 rounding is under every one of
them; no importance matrix): the dense projections and the dense tensors of the MTP block in Q6_K, Q5_K or Q4_K,
the output head in Q6_K; experts (MXFP4, copied), token embeddings (Q8_0), router, hyper-connection, `ssm_alpha` /
`ssm_beta` and indexer tensors unchanged. Mean KLD against the MXFP4-Q8_0 file on the same build (floor zero):

| dense type | file GiB | wikitext | code | Hindi / Marathi | same top token (wiki / code / hi-mr) | perplexity wiki / code / hi-mr |
|---|---|---|---|---|---|---|
| Q8_0 (the file as published) | 51.39 | | | | | 6.879 / 3.225 / 13.77 |
| Q6_K | 50.45 | 0.0044 | 0.0062 | 0.0050 | 96.8 / 96.8 / 95.9% | 6.870 / 3.238 / 13.80 |
| Q6_K, importance matrix | 50.45 | 0.0042 | 0.0059 | 0.0045 | 97.0 / 96.8 / 96.3% | 6.886 / 3.238 / 13.79 |
| Q5_K | 50.03 | 0.0101 | 0.0117 | 0.0110 | 94.8 / 95.7 / 94.1% | 6.916 / 3.240 / 14.02 |
| Q5_K, importance matrix | 50.03 | 0.0084 | 0.0098 | 0.0092 | 95.7 / 95.9 / 93.9% | 6.899 / 3.247 / 13.90 |
| Q4_K | 49.63 | 0.0281 | 0.0291 | 0.0312 | 92.5 / 93.4 / 90.0% | 6.989 / 3.293 / 14.08 |
| Q4_K, importance matrix | 49.63 | 0.0223 | 0.0245 | 0.0240 | 92.8 / 94.4 / 92.3% | 7.002 / 3.301 / 14.10 |

The Hindi / Marathi text is 8 x 512 tokens of earlier model output in Devanagari, not a corpus. The importance
matrix is the one the file's publisher computed on the MXFP4-Q8_0 file (219 chunks of 512 tokens: model answers in
24 languages, code, math, JSON, tool calls); its text is not ours and does not contain the three texts above. It
takes 5-20% off the KLD, more the smaller the type, and changes no conclusion.

Speed with `GGML_CUDA_F32_TINY=1` (llama-bench: median of four clean rounds for Q8_0 and Q6_K; llama-server: one
request of three prompts, then 2 and 4 streams):

| dense type | pp512 | pp2048 | tg128 | server, no draft | server, MTP 1 | MTP 1: 2 / 4 streams |
|---|---|---|---|---|---|---|
| Q8_0 | 684 | 610 | 29.3 | 27.5-27.9 | 36.3-37.7 | 48.8-53.8 / 65.1-69.7 |
| Q6_K | 604 | 590 | 33.4 | 31.6-31.7 | 42.1, 42.1 | 51.9-55.2 / 67.8-72.0 |
| Q5_K, importance matrix | | | | 33.0 | 43.4 | 54.1 / 70.9 |
| Q4_K (plain and with the matrix) | | 628 (one round) | | 35.0-35.6 | 45.1, 45.2 | 56.1-58.3 / 76.6-77.8 |

Q6_K: +12-15% decode, -12% on a 512-token prompt and -3% on a 2048-token one (MMQ is slower on Q6_K than on Q8_0),
0.94 GiB less memory, for a KLD of 0.004-0.006. Q5_K with the matrix: +18-19% decode for 0.008-0.010. Q4_K: +20-29%
decode for 0.022-0.031, two to three times what IQ4_NL costs Inkling 2 Mini against BF16. None is free on a model
whose floor is zero. Q4_K gains less than its bytes (3.48 against 5.26 GiB per token would be +51%): the K-quant
matrix-vector kernels do not read at the rate the Q8_0 one does, and the fixed part of a step does not shrink. The
dense tensors were BF16 before the publisher rounded them to Q8_0, so each of these files is rounded twice; a
conversion from the original weights would be the cleaner source for a file that is meant to stay.

Behaviour of the Q6_K file against the Q8_0 file under the same server (MTP 1, low reasoning effort, seeds 1-3): a
42-card tool-use battery 125/126 for both (each misses one card, not the same one), an edit-format probe 35/36 for
both (not the same item), and eight qualitative prompts (arithmetic, code, a summary, Hindi, Marathi, a translation
into both, two classifications) answered correctly by both. The battery is saturated, so this does not show the
file is free; the KLD is the stricter number.

## What did not pay

- **MXFP4 experts on the fp16 WMMA kernel of series 20** (`mul_mat_id_q8_0_f16` with an MXFP4 staging step: the codes
  times the power-of-two block scale are exact in fp16). CPU reference 149/149. Slower than MMQ at every batch size
  tried: 512 tokens up 5.8 -> 9.9-11.0 ms, down 6.0 -> 16.9-17.6 ms; 2048 tokens up 12.3 -> 12.1-12.3 ms, down
  14.7 -> 22.6-23.1 ms. Building the fp16 bits directly instead of rounding from f32 moved the 512-token numbers by 10%
  and the 2048-token ones not at all: the kernel is bound by staging 256 rows through LDS per 32 values of K for
  tiles that hold 16-48 of their 128 columns. It would need 128 columns per expert, a ubatch of ~6500 tokens. Not
  committed.
- **`PAD`** is 5% of a synchronized batch profile, but the two large pads of a GDP layer (19 MB results, rows of 128)
  already take upstream's block-per-row kernel and copy at 110-125 GB/s in the op benchmark (210 us); 32-bit
  indices in the flat kernel for narrower rows change nothing for them. Not committed.
- **Dim 0 `CONCAT` through a (value, row) grid** instead of a 64-bit division per value: 386 / 510 us against the
  stock kernel's 253 / 362 us at 512 tokens, faster only at 2048 (917 / 1255 against 1072 / 1435). The stock kernel
  already copies at 180 GB/s; the profile's 0.8 ms per call was the synchronization. Not committed.
- **`GGML_CUDA_Q8_F16_WMMA=1`** (series 19) on the dense projections: 0-14% per call at 512 tokens against MMQ at
  15-16 TFLOPS, slower for 3072 x 12288 at 2048 tokens. In the model +4-5% of prompt throughput for a mean KLD of
  0.0015-0.0019, where this model's floor is zero. A trade, see the table.
- **`GGML_CUDA_INKLING_F32_GEMM=2`** on the router (512 x 3072 f32, 28 per batch): 836-853 -> 355-368 us per call,
  14 ms of a 900 ms batch, within the spread of the rounds in llama-bench, for a mean KLD of 0.0016-0.0021 (a last-bit
  change of a router logit changes which expert a near-tied token gets). Not worth it here.
- **MTP with more than one draft token**, see below.
- **`LLAMA_SERVER_SPEC_MAX_SLOTS=1`** with MTP: 43.1 and 66.0 t/s at 2 and 4 streams against 53.8 and 69.7 without it.
- A fused hyper-connection write (mix + write + `ADD` in one kernel, which needs the mix moved next to the `ADD`
  in `graph_optimize`) was not built: with the tiny kernel the mix and the write are 0.2 ms per write, 15 ms of a
  512-token batch of about 830 ms, so fusing them with the `ADD` can save 2% of a batch at most.
