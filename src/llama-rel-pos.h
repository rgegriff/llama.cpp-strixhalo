#pragma once

// relative position indices for the indexed attention bias (Inkling 2):
//   out[i*n_kv + j] = d if 0 <= d < extent else extent, d = pos[i] - pos of cell list(i)[j], extent for empty cells
// header-only so that tests/test-rel-pos-fill.cpp can compare the two fills without a model

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

struct llama_rel_pos_args {
    int64_t         n_kv;
    int64_t         n_tokens;
    int64_t         n_tps;       // tokens per row slice (rows only)
    const int32_t * pos;         // [n_tokens] token positions
    const int32_t * stream;      // [n_tokens] KV stream of each token
    const int32_t * const * cell_pos; // per stream: [n_cells] cell positions, -1 = empty
    const int32_t * rows;        // [n_slices][n_kv] cell index per key (-1 = none), or nullptr: key j is cell j
    uint32_t        extent;
};

// the original per-element loop, kept as the reference
static inline void llama_rel_pos_fill_ref(const llama_rel_pos_args & a, int32_t * out) {
    for (int64_t i = 0; i < a.n_tokens; ++i) {
        const int32_t * cp   = a.cell_pos[a.stream[i]];
        const int32_t * list = a.rows ? a.rows + (i/a.n_tps)*a.n_kv : nullptr;
        for (int64_t j = 0; j < a.n_kv; ++j) {
            const int64_t cell = list ? list[j] : j;
            const int64_t distance = cell < 0 || cp[cell] == -1 ? -1 : int64_t(a.pos[i]) - cp[cell];
            out[i*a.n_kv + j] = distance >= 0 && distance < a.extent ? distance : a.extent;
        }
    }
}

// the same values: the cell positions of a row slice are gathered once (empty cells as 0x80000000), then each
// token row is one branch-free unsigned subtract-and-clamp; token rows split over n_threads threads
static inline void llama_rel_pos_fill_fast(const llama_rel_pos_args & a, int32_t * out, int n_threads) {
    const uint32_t ext = a.extent;

    auto work = [&](int64_t i0, int64_t i1) {
        std::vector<uint32_t> gp(a.n_kv);
        int64_t key_slice = -1, key_stream = -1;
        for (int64_t i = i0; i < i1; ++i) {
            const int64_t slice = a.rows ? i/a.n_tps : 0;
            if (slice != key_slice || a.stream[i] != key_stream) {
                key_slice = slice; key_stream = a.stream[i];
                const int32_t * cp   = a.cell_pos[a.stream[i]];
                const int32_t * list = a.rows ? a.rows + slice*a.n_kv : nullptr;
                for (int64_t j = 0; j < a.n_kv; ++j) {
                    const int64_t cell = list ? list[j] : j;
                    const int32_t p = cell < 0 ? -1 : cp[cell];
                    gp[j] = p < 0 ? 0x80000000u : (uint32_t) p;
                }
            }
            int32_t * o = out + i*a.n_kv;
            const int32_t pi = a.pos[i];
            if (pi < 0 || ext > 0x7fffffffu) {
                // outside the range the unsigned trick covers: exact int64 arithmetic
                for (int64_t j = 0; j < a.n_kv; ++j) {
                    const int64_t distance = gp[j] == 0x80000000u ? -1 : int64_t(pi) - int64_t(gp[j]);
                    o[j] = distance >= 0 && distance < ext ? distance : ext;
                }
                continue;
            }
            // pi, p in [0, 2^31): pi - p wraps to >= 2^31 > ext when p > pi; an empty cell gives pi + 2^31 >= 2^31
            const uint32_t upi = (uint32_t) pi;
            const uint32_t * g = gp.data();
            for (int64_t j = 0; j < a.n_kv; ++j) {
                const uint32_t d = upi - g[j];
                o[j] = (int32_t) (d < ext ? d : ext);
            }
        }
    };

    n_threads = (int) std::max<int64_t>(1, std::min<int64_t>(n_threads, a.n_tokens));
    // below ~1M elements the thread start costs more than it saves
    if (n_threads == 1 || a.n_tokens*a.n_kv < (1 << 20)) {
        work(0, a.n_tokens);
        return;
    }
    std::vector<std::thread> th;
    const int64_t per = (a.n_tokens + n_threads - 1)/n_threads;
    for (int t = 1; t < n_threads; ++t) {
        const int64_t i0 = t*per, i1 = std::min(a.n_tokens, i0 + per);
        if (i0 < i1) {
            th.emplace_back(work, i0, i1);
        }
    }
    work(0, std::min(a.n_tokens, per));
    for (auto & t : th) {
        t.join();
    }
}

// threads of the fill in llama_kv_cache::set_input_relative_pos: min(8, cores)
static inline int llama_rel_pos_n_threads() {
    static const int n = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    return n;
}
