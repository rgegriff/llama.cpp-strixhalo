# Qwen4-35B-A3B (qwen4exp) prompt batches on gfx1151

Model: Q8_0, 40 layers (30 recurrent, 10 sparse attention), 256 experts / 8 used, 4 hyper-connection streams, n_embd
2048. All numbers: one 512-token prompt batch at depth 0, `GGML_CUDA_OP_STATS=2` (synchronized), real text
(wikitext through llama-perplexity). llama-bench's random tokens route to fewer experts and under-state the expert
matmuls (1175 / 1364 us against 1363 / 1562 us on text).

## Where the batch went (598 ms)

| item | ms | note |
|---|---|---|
| MoE `MUL_MAT_ID` gate, up, down (MMQ, J=16) | 167 | 285 MB of q8_0 per call; see below |
| dense q8_0 `MUL_MAT` | 155 | attn_qkv_gate 2048 -> 12288: 1827 us |
| conv state `CONCAT` of the recurrent layers | 33 | 812 us, strided source |
| gated delta net and its inputs | 32 | not looked at |
| hyper-connection pre / post | 40 | 195 / 310 us for 38 MB each |
| hyper-connection down, bf16 and q8_0 (260 rows of 8192) | 44 | 482 / 638 us |
| MoE weighted reduction | 23 | 565 us for 38 MB |
| PLE conv as im2col + mul_mat | 9 | one layer |

## What changed

| change | per call (us) | per batch |
|---|---|---|
| fused conv state above 32 tokens (`ssm_conv_state_long_token_f32`) | 812 + 153 -> 160 | -32 ms, bit-identical |
| MoE weighted reduction, blocks in memory order | 579 -> 192 | -15 ms, bit-identical |
| hc post on a 2-D grid | 247 -> 204 | -3 ms, bit-identical |
| depthwise conv with a bf16 kernel (PLE) | 6500 -> 330 | -9 ms, summation order |
| `GGML_CUDA_BF16_WMMA=2`: hc down | bf16 482 -> 300, q8_0 636 -> 200 | -24 ms, off by default |
| `GGML_CUDA_INKLING_Q8_DENSE=1` (existing switch) | qkv_gate 1827 -> 1083, 4096x2048 708 -> 439 | -46 ms, off by default |

Synchronized total with everything: about 440 ms.

End to end, 40 x 512 tokens of text, tok/s, 3 interleaved rounds (the time includes llama-perplexity's host work):
base 768 / 746 / 740, defaults 837 / 821 / 844, with Q8_DENSE + BF16_WMMA 947 / 955 / 950 (other session, defaults
there 857 / 829 / 828).

`GGML_CUDA_INKLING_F32_GEMM=1` (the MoE router on the tiled fp32 kernel) is slower end to end: 923 against 950 with
the two switches above, 825 against 838 alone. The synchronized profile showed the router at 319 -> 159 us; BLAS
calls are slower under per-op synchronization than in a running stream, so their profile times overstate what
replacing them saves. The same held for the 64-row bf16 beta/alpha matmul (316 -> 94 us in the profile, no change
end to end).

KLD against the base build (code prompt, c4096 x 16 chunks): the three bit-identical changes 0.000000 (max 0.000065,
the resolution of the logit file); a 256-token ubatch on the unchanged arithmetic 0.0078; defaults 0.0079; Q8_DENSE
0.0079; BF16_WMMA=2 0.0083; both with F32_GEMM 0.0080. Same top token 97.4-97.5% in all of them. Every change of
arithmetic lands on the same value on this model.

## What did not pay

- A dedicated WMMA kernel for the Q8_0 experts in the structure of the IQ4_NL one (128 rows x 64 tokens per workgroup,
  expert-aligned tiles; `mmq-q8-wmma-dropped.cu`). Correct (test-backend-ops MUL_MAT_ID 1544/1544) but not faster
  than MMQ J=16: 1909 against 1363 us in the model, 1858 against 1927 us at 512 tokens and 5792 against 3428 us at
  2048 tokens with uniform routing. One finding from it: `mm_ids_helper` puts the skipped slots (id -1) first in the
  compact order, so a tile plan has to start after them. `plan_tiles` in `mmq-inkling-moe.cu` assumes they come last.
- The same kernel for dense q8_0 with a row count that is not a multiple of 128: 1492 against 638 us. Three row tiles
  of a long K are too few workgroups, and each row tile reads all activations again.
- bf16 WMMA with 128 x 64 tiles: 629 against 482 us, for the same reason. What works for few rows is one workgroup
  with all rows, so the activations (the larger operand) are read once, and a split K for the workgroup count.
- A larger ubatch. The expert matmuls get cheaper per token (256 / 512 / 1024 / 2048 tokens: 1139 / 1363 / 2267 /
  3664 us), but the gated delta net (1.07 -> 9.6 ms), the attention and several copies grow faster than the batch:
  2303 ms per 2048 tokens against 4 x 598.

## The expert matmuls

At 512 tokens a call is mostly memory: about 0.9 ms that does not depend on the token count and 1.4 us per token.
With uniform routing all 256 experts are read (285 MB) in 1.9 ms, 150 GB/s; the streaming roof of this machine is
about 230 GB/s. That gap, up to a third of 167 ms, is the largest item left. Not tried: the tiles of one expert next
to each other in launch order for the MMQ path, and a tile width other than 16 for 16 tokens per expert.
