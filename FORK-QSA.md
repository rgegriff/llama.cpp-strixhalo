# Sparse attention over K/V row lists on AMD WMMA (branch qsa-rocm)

Base: upstream 42db93ea2. Target: ROCm/HIP on RDNA3 and later (tested on gfx1151).

## What it does

Models with a k-pool sparse attention (qwen4exp QSA) attend to a few thousand selected cache cells per query.
Upstream builds one list of K/V rows per token (decode, drafts) or per group of 8 tokens (prompts) and runs
`ggml_flash_attn_ext_rows` over the lists, but only on NVIDIA. On HIP the op was reported as unsupported, the fused
op probe failed, and the model fell back to a dense mask over the whole cache.

- `ggml-cuda/fattn-mma-f16.cuh`: kernel variant of the MMA/WMMA flash attention that loads K/V through the row
  list, for head sizes 128 and 256. It is a separate template instance, so the dense kernels keep their direct loads.
- `ggml-cuda/fattn.cu`: kernel selection for row lists on WMMA devices.
  - one query per list (decode, drafts, verify batches): for an f16 cache with 8 query heads per K/V head the tile
    kernel (`fattn-tile.cuh`, row indirection without a bias, head size 256), which reads the listed rows once for
    the 8 heads. Else the vec kernel, which reads the listed rows of f16, bf16, q8_0 and q4_0 caches in place.
    Nothing is converted on this path. The mask scan is skipped for lists of up to 4096 rows (one launch less).
  - several queries per list (prompts): WMMA kernel on f16 tiles. An f16 cache is read in place. A quantized or bf16
    cache is converted to f16 first: only the listed rows for q8_0 while the lists are shorter than the cache, else
    (and for the other types) the whole cache, as the dense path does on every call.
- `src/llama-context.cpp`, `src/models/qwen4exp.cpp`: second fused op probe with 16 tokens per sequence
  (`cparams.fused_kv_rows_multi`). The first probe has one token per sequence and only exercises the single query
  kernel. If a backend or K/V type has no kernel for several queries per list, prompts keep the dense mask and the op
  never lands on the CPU; decode still uses the lists.

- `src/models/qwen4exp.cpp`: decode graphs (one list per token) keep the mask below `LLAMA_KV_ROWS_DECODE_MIN_KV`
  cache cells. Per QSA layer the lists cost two list ops and an indirect kernel where the mask path has one mask op
  and a dense kernel; on gfx1151 the dense pass is cheaper below about 8k cells (by about 50 us per layer at 2k).

## Switches

| variable | values |
|---|---|
| `GGML_CUDA_FATTN_ROWS_WMMA` | `1` (default): row lists for decode and prompts. `0`: op unsupported, dense mask everywhere (same as before this branch). `2`: WMMA kernel also for single queries (slower, for comparison). `3`: row lists for single queries only, prompts keep the dense mask. `4`: as 1 with the vec kernel for single queries on f16 too. |
| `LLAMA_KV_ROWS_DECODE_MIN_KV=<n>` | decode graphs use the row lists from n cache cells on (default 8192, `0`: always, as upstream). Prompts use them at any size. |
| `LLAMA_KV_ROWS_DISABLE=1` | upstream switch: never build row lists (dense mask path). |
| `GGML_CUDA_OP_STATS_SKIP=<n>` | profiling: drop the op statistics of the first n graph evaluations (the depth fill). |

## Tests

`test-backend-ops -o FLASH_ATTN_EXT -p 'n_cells='` runs the row list cases, including the Qwen4 shapes added here
(head size 256, 16 query heads on 2 K/V heads, 1 query x 1/4/8 lists and 512 queries in 64 lists, 16k and 64k cells,
f16/bf16/q8_0/q4_0).

## Limits

- Head sizes other than 128 and 256 have no multi-query row kernel on WMMA: the probe then keeps the dense mask for prompts.
- No row converter for q4_0 and bf16: a short prompt deep in a long context converts the whole cache per layer
  (the dense path does the same).
- The single query path is launch bound, not bandwidth bound (attention + combine, and two list ops per layer).
- The pooled keys of the indexer are gathered every step (get_rows over n_kv/4 rows per QSA layer): the largest
  cost that still grows with depth at decode.
