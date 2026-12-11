// Dump the MoE router's top-k expert ids and weights for every layer visit
// (including each pass of a looped core) while prefilling a prompt and then
// decoding greedily. The output path comes from ROUTING_DUMP; ROUTING_WNAME
// names the weights tensor (default ffn_moe_weights_norm, e.g.
// ffn_moe_weights_softmax for models that do not normalize).
//
// Record: int32 header {phase, il, kind, k, n_tokens}, then k*n_tokens values
// (kind 0 = expert ids as int32, kind 1 = weights as float32), token-major.
// phase 0 = prefill, 1 = decode.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static FILE *       g_out   = nullptr;
static int          g_phase = 0;
static const char * g_wname = "ffn_moe_weights_norm";

// "<name>-<il>": 0 for the ids, 1 for the weights, -1 for any other tensor
static int match(const char * name, int * il) {
    const char * dash = strrchr(name, '-');
    if (!dash) {
        return -1;
    }
    const size_t n = dash - name;
    int kind = -1;
    if (n == strlen("ffn_moe_topk") && !strncmp(name, "ffn_moe_topk", n)) {
        kind = 0;
    } else if (n == strlen(g_wname) && !strncmp(name, g_wname, n)) {
        kind = 1;
    }
    if (kind < 0 || dash[1] == '\0') {
        return -1;
    }
    // only "<name>-<il>": views and reshapes of the tensor ("<name>-<il> (reshaped)") are the same data
    for (const char * c = dash + 1; *c; ++c) {
        if (*c < '0' || *c > '9') {
            return -1;
        }
    }
    *il = atoi(dash + 1);
    return kind;
}

static bool cb(struct ggml_tensor * t, bool ask, void *) {
    int il = 0;
    const int kind = match(t->name, &il);
    if (ask) {
        return kind >= 0;
    }
    if (kind < 0) {
        return true;
    }
    // ids: [k, n_tokens] (a view of the argsort); weights: [k, n_tokens] or [1, k, n_tokens]
    const int d = kind == 1 && t->ne[0] == 1 ? 1 : 0;
    const int64_t k  = t->ne[d];
    const int64_t nt = t->ne[d + 1];
    const size_t  s0 = t->nb[d];
    const size_t  s1 = t->nb[d + 1];
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<int32_t> out(k*nt);
    for (int64_t j = 0; j < nt; ++j) {
        for (int64_t i = 0; i < k; ++i) {
            memcpy(&out[j*k + i], raw.data() + j*s1 + i*s0, 4);
        }
    }
    const int32_t hdr[5] = { g_phase, il, kind, (int32_t) k, (int32_t) nt };
    fwrite(hdr, 4, 5, g_out);
    fwrite(out.data(), 4, out.size(), g_out);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * path = getenv("ROUTING_DUMP");
    if (!path) {
        LOG_ERR("set ROUTING_DUMP to the output file\n");
        return 1;
    }
    if (getenv("ROUTING_WNAME")) {
        g_wname = getenv("ROUTING_WNAME");
    }
    g_out = fopen(path, "wb");
    if (!g_out) {
        LOG_ERR("cannot open %s\n", path);
        return 1;
    }

    llama_backend_init();
    params.cb_eval           = cb;
    params.cb_eval_user_data = nullptr;
    params.warmup            = false;
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx   = init->context();
    if (!model || !ctx) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    LOG_INF("prompt tokens: %zu, decode: %d\n", toks.size(), params.n_predict);
    const int nb = params.n_batch;
    g_phase = 0;
    for (size_t i = 0; i < toks.size(); i += nb) {
        const int n = std::min<int>(nb, toks.size() - i);
        common_batch batch = common_batch_get_one(ctx, toks.data() + i, n);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("prefill failed\n");
            return 1;
        }
    }
    g_phase = 1;
    std::string gen;
    for (int t = 0; t < params.n_predict; ++t) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int v = 1; v < n_vocab; ++v) {
            if (lg[v] > lg[best]) {
                best = v;
            }
        }
        if (llama_vocab_is_eog(vocab, best)) {
            break;
        }
        gen += common_token_to_piece(ctx, best);
        common_batch batch = common_batch_get_one(ctx, &best, 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("decode failed\n");
            return 1;
        }
    }
    fclose(g_out);
    LOG_INF("generated: %s\n", gen.c_str());
    llama_backend_free();
    return 0;
}
