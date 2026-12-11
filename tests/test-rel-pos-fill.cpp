// CPU-only check: the fast relative-position fill of llama_kv_cache matches the original loop bit for bit
#include "../src/llama-rel-pos.h"

#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937 rng(42);
    int n_fail = 0, n_case = 0;
    struct shape { int64_t n_kv, n_tokens, n_slices, n_streams; };
    const shape shapes[] = {
        {1, 1, 1, 1}, {7, 3, 1, 1}, {256, 64, 1, 1}, {4096, 512, 1, 1}, {2048, 1024, 1, 1}, // above 1<<20: threaded
        {1536, 1024, 2, 2}, {3000, 1024, 4, 1}, {512, 96, 3, 3},
    };
    for (const auto & sh : shapes) {
        for (int with_rows = 0; with_rows < 2; ++with_rows) {
            for (uint32_t extent : {1u, 64u, 1024u, 8192u, 0x7fffffffu, 0x80000005u}) {
                for (int neg = 0; neg < 2; ++neg) {
                    const int64_t n_cells = sh.n_kv + 37;
                    const int64_t n_slices = with_rows ? sh.n_slices : 1;
                    std::vector<std::vector<int32_t>> cp(sh.n_streams, std::vector<int32_t>(n_cells));
                    std::vector<const int32_t *> cpp;
                    const int32_t base = (int32_t) (rng() % 200000);
                    for (auto & v : cp) {
                        for (auto & p : v) {
                            p = rng() % 10 == 0 ? -1 : base + (int32_t) (rng() % (sh.n_kv + 2048)) - 1024;
                            if (p < 0) p = -1;
                        }
                        cpp.push_back(v.data());
                    }
                    std::vector<int32_t> rows(n_slices*sh.n_kv);
                    for (auto & r : rows) r = rng() % 13 == 0 ? -1 : (int32_t) (rng() % n_cells);
                    std::vector<int32_t> pos(sh.n_tokens), stream(sh.n_tokens);
                    const int64_t n_tps = sh.n_tokens / n_slices;
                    for (int64_t i = 0; i < sh.n_tokens; ++i) {
                        pos[i] = base + (int32_t) sh.n_kv + (int32_t) i - (int32_t) (rng() % 64);
                        if (neg && i % 5 == 0) pos[i] = -(int32_t) (rng() % 100) - 1;
                        stream[i] = (int32_t) ((i / std::max<int64_t>(1, sh.n_tokens / sh.n_streams)) % sh.n_streams);
                    }
                    const llama_rel_pos_args a = { sh.n_kv, sh.n_tokens, n_tps, pos.data(), stream.data(), cpp.data(),
                        with_rows ? rows.data() : nullptr, extent };
                    std::vector<int32_t> ref(sh.n_kv*sh.n_tokens), out(sh.n_kv*sh.n_tokens);
                    llama_rel_pos_fill_ref(a, ref.data());
                    for (int nt : {1, 3, 8}) {
                        std::fill(out.begin(), out.end(), 0x5a5a5a5a);
                        llama_rel_pos_fill_fast(a, out.data(), nt);
                        ++n_case;
                        if (memcmp(ref.data(), out.data(), ref.size()*sizeof(int32_t)) != 0) {
                            ++n_fail;
                            printf("FAIL n_kv %lld n_tokens %lld rows %d extent %u neg %d threads %d\n",
                                (long long) sh.n_kv, (long long) sh.n_tokens, with_rows, extent, neg, nt);
                        }
                    }
                }
            }
        }
    }
    printf("%d/%d cases bit-identical\n", n_case - n_fail, n_case);
    return n_fail ? 1 : 0;
}
