# Nanbeige4.3-3B prompt batches on gfx1151

Model: `nanbeige`, 22 stored layers run twice (44 layer visits per token, the same weights in both passes, output_norm
between the passes), dense, hidden 3072, ffn 10752, 48 query heads over 8 K/V heads of 128, vocabulary 166144. Q8_0.
All numbers: llama-bench or one prompt batch at depth 0 with `GGML_CUDA_OP_STATS=2` (synchronized).

## Floors

- Prompt: 143.1M matmul weights per layer x 44 visits x 2 = 12.6 GFLOP per token. The register-only fp16 WMMA loop
  (`fa-prefill/wmma_peak.hip -DPEAK_RANDOM`) ran at 43-50 TFLOPS on the day, which would be 3,400-4,000 t/s; no kernel
  that reads its operands from memory and LDS gets near it (see the ablations).
- A prompt batch also reads every weight twice, whatever its size: 2 x 3.35 GB + 0.54 GB (output head) at ~230 GB/s is
  about 30 ms. Measured: 16 tokens 51 ms, 48 tokens 110 ms, 128 tokens 160 ms, then about 0.85 ms per token.
- Decode: the same 7.2 GB per token, 31.5 ms, ~32 t/s. Measured 28.4 t/s (tg128), 39.5 ms synchronized: the fused
  gate/up/SwiGLU matvec reads its 70 MB in 323 us (217 GB/s). Nothing to gain there but fewer bytes (Q4_K_M: 42 t/s) or a
  draft model (DFlash2: 47 t/s on a code prompt).

## Where a 512-token batch went (base, 1494 ms under load; shares)

MUL_MAT 78% (MMQ, 11-13 TFLOPS), FLASH_ATTN_EXT 10% (1.19 ms for 512 x 512 x 48 heads, 5.4 TFLOPS), ROPE 3.7%, SwiGLU
2.8%, ADD 2.3%, RMS norm 1.6%.

## What changed

| change | per call (us) | per batch |
|---|---|---|
| `GGML_CUDA_Q8_F16_WMMA=1`: ffn_gate/up 10752 x 3072 | 2630 -> 1400-1990 | |
| ffn_down 3072 x 10752 | 2990 -> 1810-2260 | |
| attn_q 6144 x 3072, attn_output 3072 x 6144 | 1470 / 1700 -> 900 / 1000 | |
| attn_k/v 1024 x 3072 | 260 -> 215 | MUL_MAT: 301 ms of a 414 ms batch |
| residual add and SwiGLU in the store of the matmul | 87 x 95 + 43 x 350 gone | 414 -> 398 ms |

llama-bench, Q8_0, two interleaved rounds (t/s): pp331 725 / 670 -> 998 / 1004, pp512 838 -> 1171 / 1148 (one base
run of round 1 was disturbed: 683 +- 277), pp2048 764 / 765 -> 1002 / 1005, tg128 28.38 / 28.44 -> 28.45 / 28.43 (control:
the path is not taken below 48 columns). Q4_K_M (control, other weight types): 1042 -> 1049.

Classification-shaped requests through llama-server (64 inputs of ~331 prompt tokens, one output token, prompt cache
off, one slot per client; aggregate prompt t/s, two rounds): 1 slot 661 / 658 -> 919 / 934, 4 slots 681 / 710 ->
905 / 938, 8 slots 686 / 695 -> 891 / 879, 16 slots 686 / 662 -> 907 / 911. More slots do not add throughput: a
batch of one input already fills the matmuls, and `llama-batched-bench` is flat at 1,070-1,190 t/s from 6 to 16
sequences for -ub 512, 1024 and 2048.

## Arithmetic

`-ub 256` against `-ub 512` gives a mean KLD of 0 on this model (MMQ's result for a column does not depend on the
batch), so the yardstick is the same matmuls with f32 activations and f32 sums (`GGML_CUDA_Q8_F16_WMMA_REF=1`, a naive
kernel). Against that reference:

| | wikitext 8 x 512 | code 1 x 4096 |
|---|---|---|
| MMQ (base) | 0.0037, same top token 97.4% | 0.0095, 98.1% |
| `GGML_CUDA_INKLING_Q8_DENSE=1` | 0.0035, 96.9% | |
| `GGML_CUDA_Q8_F16_WMMA=1` | 0.0008, 99.7% | 0.0001, 99.7% |

Against the base build (wikitext 100 x 512 / code 8 x 4096): 0.0067 / 0.022, same top token 97.1% / 97.4%; that distance
is MMQ's 8-bit activations. The CPU backend is no reference here: it quantizes the activations to 8 bits as well
(0.0028 from MMQ). With and without the fused store the logits are the same to the last printed digit.

## What limits the kernel

Compile-time ablations of the 8-wave kernel on ffn_gate, 512 columns (19.5 TFLOPS as shipped):

| ablation | TFLOPS |
|---|---|
| no loads from memory after the first chunk | 24.9 |
| no conversion and LDS stores after the first chunk | 21.7 |
| both | 25.0 |
| no barriers after the first chunk | 19.5 |
| both, and one column fragment address for all tiles | 27.7 |
| WMMAs alone (`wmma_peak.hip`) | 43-50 |

The LDS fragment loads (20 x 16 bytes per lane for 16 WMMAs) are the largest item, as in the attention kernels. The
loads from memory are next: a workgroup reads 256 rows x 34 bytes and 128 columns x 64 bytes per 32 K, 272 MB per
ffn_gate call of 512 columns if no load is served from a cache, 1.2 ms at 230 GB/s against 1.4-1.8 ms measured.

## What did not pay

- 4 waves (128 rows) or 16 waves (512 rows) per workgroup; 4 x 4 instead of 2 x 8 accumulator tiles per wave.
- The row tiles as the fast launch dimension (ffn_gate at 512 columns: 3090 against 2040 us with 4 waves).
- Two chunks in flight instead of one (253 VGPRs, same speed).
- One fp16 conversion of the activations for the matmuls that share them (q/k/v, gate/up): within the noise.
- A second launch with a narrower tile for the last columns: 42 workgroups alone do not fill the GPU, pp331 was 803 t/s
  against 970 with three equal tiles in one launch.
- A kernel at the VGPR limit: runtime ablation flags pushed the 2 x 8 kernel to 256 VGPRs with 450-540 bytes of
  scratch, 3.5x slower. Check `.vgpr_count` and `.private_segment_fixed_size` in the ISA after every change.
- More server slots or a larger ubatch for many short inputs (above).

## Left

- Attention: 1.19 ms per call at 512 tokens, 12% of the batch, 5.4 TFLOPS. Upstream's WMMA kernel runs it with
  ncols2 = 2 because the GQA ratio is 6; a kernel that reads K/V once per K/V head (as the Inkling 2 prefill kernel
  does for a ratio of 3) should take a third. Worth 6-9% of a 331-512 token batch, more for longer prompts.
- ROPE of Q (286 us for 12.6 MB, 88 GB/s) and the fused RMS norm: about 4% together.
- The same matmul path for Q4_K/Q5_K/Q6_K weights (Q4_K_M is at 1,045 t/s on MMQ, so this only pays if a smaller file is
  wanted for decode speed).
- Tiny ops of the last layer (one output row) show up at 2-9 ms each in synchronized profiles of a prompt batch and at
  30 us in a decode profile; not understood, 10-15 ms per batch if real.
