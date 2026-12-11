# Inkling 2 Mini DSpark draft head in llama.cpp

Status (2026-12-11): superseded. Upstream added Inkling 2 DSpark support in #32218 (`33aeb17f8`), with its
own converter (`conversion/inkling2.py`) and graph (`src/models/dspark.cpp`); the fork drafts with that. The fork's
own port (a `BACKBONE_INKLING2` for the dflash/DSpark draft, a per-sequence device ring for the markov head's
features, a standalone converter from `mtp.safetensors`) was written before #32218 landed and was not carried over
the rebase; it is kept out of tree. What follows is the analysis of the reference forward made for that port. It is
still the quickest way to check upstream's graph against vLLM's when acceptance looks wrong.

Reference: vLLM main `vllm/models/inkling2/nvidia/dspark.py`, `ops/dspark.py`,
`speculator.py`, `loop.py` (fetched 2026-11-24). The checkpoint is
`thinkingmachines/Inkling-2-Mini/mtp.safetensors` (636 MB BF16), config
`mtp_config` in config.json.

## Draft forward (what the reference computes)

Notation: H = 2304 (hidden), V = 201024 (padded vocab, 200058 real tokens),
R = 256 (markov_rank), B = 8 (block_size), T = 4 taps (target_layer_ids
[5, 23, 41, 48]), 3 draft layers, 24 q heads / 8 kv heads, head_dim 128,
eps 1e-6, rope theta 1e6 (neox style, full 128 dims, no scaling),
local layers {0, 2} with sliding window 1024, layer 1 global.

### Target features (per committed token)

`F_t`, t = 0..3, is the target's **layer input** (the running partial residual
`stack[num_blocks]`, i.e. `cur` before the attn_res mix) at *visit* 5, 23, 41,
and the final-norm output (visit 48 == len(visits)). Visits enumerate the 48
layer evaluations of the looped model: prelude 0..5, core passes
6..17 / 18..29 / 30..41, coda 42..47.

llama.cpp `inkling2_loop` cache-slot ids: visit v -> slot
`v` (v < 18), `24 + (p-1)*12 + idx` for pass p >= 1, `v - 24` for the coda,
`48 == n_layer` for the final norm output. So target_layer_ids [5,23,41,48]
become GGUF `dflash.target_layers = [5, 29, 47, 48]` (ascending, which the
device-buffer feature path requires). The converter does this mapping.

### Fusion (per draft layer i, and row 3 for the markov head)

    alpha = softmax(fuse_weight.float(), dim=-1)          # [4, 4]
    mix_i = sum_t alpha[i, t] * F_t                        # fp32
    ctx_i = rmsnorm(mix_i) * dflare_norm_i                 # layers.i.dflare_norm
    f_rnn = rmsnorm(sum_t alpha[3, t] F_t) * markov_head.dflare_norm   # last committed token only

### Context KV (injection, every committed token at its position p)

    k = k_norm_ctx(k_proj_ctx(ctx_i)) per head, rope(p);  v = v_proj_ctx(ctx_i)
    written into layer i's KV cache at position p

### Block decode (anchor + 7 masks at positions n .. n+7, n = anchor position)

    x[0] = target.embed_norm(target.embed_tokens(anchor))   # tok_norm(tok_embd[anchor])
    x[1..7] = mask_embed
    for layer i:
        h = input_layernorm(x)
        q,k,v = q_proj/k_proj/v_proj(h); q = q_norm(q), k = k_norm(k) per head; rope(q,k)
        write k,v into the cache at the block positions
        attention, scale 1/sqrt(128), bidirectional within the block, over
          keys = block + (local: the 1024 context positions before the block
                        | global: all context)                      -> o_proj
        x = x + attn; h2 = post_attention_layernorm(x); x = x + down(silu(gate(h2)) * up(h2))
    hidden = norm(x)                                                  # [H, 8]
    base = lm_head(hidden)                                            # bf16 GEMM, target's lm_head, no softcap yet

llama.cpp SWA convention: `n_swa = 1024 + 1` with `block_uniform` masks (every
block query uses the anchor's mask row), as the Mistral Large 4 DSpark port does.

### Markov head (`rnn_hidden`), predictions from block positions 1..7

`sample_from_anchor = false`: position 0 is the bonus (anchor) and predicts
nothing; mask k predicts token n+k. rnn_proj.weight is [3R, 2R+2H], input
order `[state, markov_w1[prev], hidden_i, f_rnn]`.

    state = 0 [R]; prev = anchor
    for i in 1..7:
        raw = rnn_proj @ [state; markov_w1[prev]; hidden_i; f_rnn] + b      # [3R] = gate|cand|out
        g = sigmoid(gate); c = tanh(cand)
        state = g * state + (1 - g) * c
        latent = tanh(out)
        bias = lm_head @ (hidden_out.W @ latent + hidden_out.b)            # folded: fold_w [V,R] = lm_head @ W, fold_b = lm_head @ b
        logits_i = 30 * tanh((base_i + bias) / 30)                         # softcap AFTER adding the bias
        prev = argmax(logits_i[:200058])  (or sample)

The fold is what makes the chain cheap: 7 sequential reads of a [V, 256] F16
matrix (103 MB) instead of 7 reads of the lm_head. The converter computes it
from the target GGUF's `output.weight` (Q8_0, dequantized), so the draft GGUF
is paired with the target quant it was built against.

### Draft sampling

vLLM: greedy argmax or `draft_sample_method=probabilistic` (gumbel sampling
of the softcapped logits, temperature of the request). llama.cpp: the chain
is greedy in-graph; the backend sampler (top-k 10) picks the final token from
the biased, softcapped logits of each position.

## llama.cpp mapping

* arch `dflash`, variant DSPARK, new backbone INKLING2 (detected by
  `blk.0.attn_k_ctx.weight`). New tensors: `blk.N.attn_k_ctx`, `attn_v_ctx`,
  `attn_k_norm_ctx`, `dflare_norm`; root `markov_norm`, `fuse_alpha` (already
  softmaxed, F32 [4 taps, 4 rows]), `markov_w2` = fold (F16) + `markov_w2.bias`,
  `joint_proj` = rnn_proj, `mask_embd` replicated to [H, B-1] like ML4.
  No `fc` / `enc_output_norm` (optional for this backbone), no own lm_head or
  embeddings (shared with the target through ctx_other).
* Target side: `inkling2.cpp` records `res->t_layer_inp[il] = cur` at every
  layer-slot input and `t_layer_inp[n_layer]` = final norm output.
* f_rnn transport: the token (block) batch cannot carry the last committed
  token's features, so the draft context owns a small device ring
  `aux_state [H, n_seq_max * 16 + 1]`. The injection graph writes
  f_rnn of each sequence's last token at row `seq*16 + pos % 16` (other
  tokens go to the trash row), the block graph reads row
  `seq*16 + (anchor_pos - 1) % 16`. The server injects whole verification
  batches (rejected rows too) but their positions are >= anchor, so they never
  disturb the slot that is read.
