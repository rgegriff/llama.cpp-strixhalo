#include "suffix-draft.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

static const llama_token SUFFIX_SEP = -1;

common_suffix_params common_suffix_params_parse(const char * str) {
    common_suffix_params p;
    if (str == nullptr) {
        return p;
    }
    std::string s(str);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(',', pos);
        if (end == std::string::npos) {
            end = s.size();
        }
        const std::string kv = s.substr(pos, end - pos);
        pos = end + 1;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = kv.substr(0, eq);
        const double      val = atof(kv.c_str() + eq + 1);
        if      (key == "k")       { p.k_min      = (int32_t) val; }
        else if (key == "pmax")    { p.p_max      = (int32_t) val; }
        else if (key == "alpha")   { p.alpha      = (float)   val; }
        else if (key == "nmax")    { p.n_max      = (int32_t) val; }
        else if (key == "cand")    { p.n_cand     = (int32_t) val; }
        else if (key == "walk")    { p.n_walk     = (int32_t) val; }
        else if (key == "dmin")    { p.d_min      = (float)   val; }
        else if (key == "tau")     { p.tau        = (float)   val; }
        else if (key == "qhalf")   { p.q_half     = (float)   val; }
        else if (key == "qmax")    { p.q_max      = (float)   val; }
        else if (key == "qcount")  { p.q_count    = (float)   val; }
        else if (key == "streams") { p.n_streams  = (int32_t) val; }
        else if (key == "max")     { p.max_tokens = (int64_t) val; }
    }
    p.k_min      = std::max(1, std::min(p.k_min, 32));
    p.p_max      = std::max(p.k_min, std::min(p.p_max, 1024));
    p.n_max      = std::max(1, std::min(p.n_max, 256));
    p.n_cand     = std::max(1, std::min(p.n_cand, 1024));
    p.n_walk     = std::max(p.n_cand, p.n_walk);
    p.n_streams  = std::max(1, std::min(p.n_streams, 64));
    p.max_tokens = std::max<int64_t>(1 << 16, std::min<int64_t>(p.max_tokens, (int64_t) 1 << 30));
    p.alpha      = std::max(0.01f, p.alpha);
    return p;
}

const common_suffix_params & common_suffix_params_env() {
    static const common_suffix_params params = common_suffix_params_parse(getenv("LLAMA_SPEC_SUFFIX"));
    return params;
}

uint32_t common_speculative_suffix_n_max() {
    return (uint32_t) common_suffix_params_env().n_max;
}

common_suffix_log::common_suffix_log(const common_suffix_params & params) : params(params) {
    bits = 16;
    while (bits < 24 && ((int64_t) 1 << bits) < params.max_tokens) {
        bits++;
    }
    head.assign((size_t) 1 << bits, -1);
}

void common_suffix_log::clear() {
    log.clear();
    prev.clear();
    std::fill(head.begin(), head.end(), -1);
    streams.clear();
    owners.clear();
    run   = 0;
    n_seg = 0;
}

// bucket of the gram of k_min tokens that ends at pos
uint32_t common_suffix_log::bucket(int64_t pos) const {
    uint32_t h = 2166136261u;
    for (int64_t i = pos - params.k_min + 1; i <= pos; ++i) {
        h = (h ^ (uint32_t) log[i]) * 16777619u;
    }
    h ^= h >> 15;
    h *= 0x9E3779B1u;
    return h >> (32 - bits);
}

void common_suffix_log::push(llama_token tok, bool indexed) {
    const int64_t pos = (int64_t) log.size();
    log.push_back(tok);
    prev.push_back(indexed ? -1 : -2);
    if (tok == SUFFIX_SEP) {
        run = 0;
        n_seg++;
        return;
    }
    run++;
    if (indexed && run >= params.k_min) {
        const uint32_t b = bucket(pos);
        prev[pos] = head[b];
        head[b]   = (int32_t) pos;
    }
}

// drop the older half of the log and index the rest again
void common_suffix_log::compact() {
    const int64_t cut = (int64_t) log.size() - params.max_tokens / 2;
    if (cut <= 0) {
        return;
    }
    std::vector<llama_token> log_old(log.begin() + cut, log.end());
    std::vector<int32_t>     prev_old(prev.begin() + cut, prev.end());
    log.clear();
    prev.clear();
    std::fill(head.begin(), head.end(), -1);
    run   = 0;
    n_seg = 0;
    push(SUFFIX_SEP, false);
    for (size_t i = 0; i < log_old.size(); ++i) {
        push(log_old[i], prev_old[i] != -2);
    }
    for (auto & st : streams) {
        // the kept part moved to index 1
        st.tail = st.tail >= cut ? st.tail - cut + 1 : -1;
    }
}

void common_suffix_log::sync(int32_t owner, const llama_token * tokens, size_t n, bool has_last, llama_token last) {
    const size_t n_all = n + (has_last ? 1 : 0);
    auto at = [&](size_t i) { return i < n ? tokens[i] : last; };

    if (owner < 0 || n_all == 0) {
        return;
    }
    if ((size_t) owner >= owners.size()) {
        owners.resize(owner + 1, -1);
    }
    if ((int64_t) log.size() > params.max_tokens) {
        compact();
    }

    // within a request the sequence only grows: compare the end of what is known instead of all of it
    int32_t is  = owners[owner];
    size_t  lcp = 0;
    bool    ext = false;
    if (is >= 0 && is < (int32_t) streams.size()) {
        const auto & cur = streams[is].cur;
        if (!cur.empty() && cur.size() <= n_all) {
            ext = true;
            for (size_t i = cur.size() > 32 ? cur.size() - 32 : 0; i < cur.size(); ++i) {
                if (cur[i] != at(i)) {
                    ext = false;
                    break;
                }
            }
            lcp = cur.size();
        }
    }

    if (!ext) {
        // the stream that shares the longest prefix
        is  = -1;
        lcp = 0;
        for (size_t s = 0; s < streams.size(); ++s) {
            const auto & cur = streams[s].cur;
            const size_t m = std::min(cur.size(), n_all);
            size_t l = 0;
            while (l < m && cur[l] == at(l)) {
                l++;
            }
            if (is < 0 || l > lcp || (l == lcp && l == cur.size())) {
                is  = (int32_t) s;
                lcp = l;
            }
        }
        ext = is >= 0 && lcp > 0 && lcp == streams[is].cur.size();
        if (!ext) {
            // diverged from every stream: the sequence becomes a stream of its own, in the least recently used slot
            if ((int32_t) streams.size() < params.n_streams) {
                streams.emplace_back();
                is = (int32_t) streams.size() - 1;
            } else {
                is = 0;
                for (size_t s = 1; s < streams.size(); ++s) {
                    if (streams[s].used < streams[is].used) {
                        is = (int32_t) s;
                    }
                }
                for (auto & o : owners) {
                    if (o == is) {
                        o = -1;
                    }
                }
            }
            streams[is].cur.clear();
            streams[is].tail = -1;
        }
        owners[owner] = is;
    }

    auto & st = streams[is];
    st.used = ++tick;

    if (!(ext && st.tail >= 0 && st.tail == (int64_t) log.size() - 1)) {
        // the stream does not end the log: new segment, led by the context the first new token is matched with
        push(SUFFIX_SEP, false);
        for (size_t i = lcp > (size_t) params.p_max ? lcp - params.p_max : 0; i < lcp; ++i) {
            push(at(i), false);
        }
    }
    for (size_t i = lcp; i < n_all; ++i) {
        push(at(i), true);
    }
    if (ext) {
        for (size_t i = lcp; i < n_all; ++i) {
            st.cur.push_back(at(i));
        }
    } else {
        st.cur.resize(n_all);
        for (size_t i = 0; i < n_all; ++i) {
            st.cur[i] = at(i);
        }
    }
    st.tail = (int64_t) log.size() - 1;
}

std::vector<llama_token> common_suffix_log::draft(int32_t owner, int32_t n_max, common_suffix_draft_info * info) {
    std::vector<llama_token> best;
    if (info) {
        *info = {};
    }
    if (owner < 0 || (size_t) owner >= owners.size() || owners[owner] < 0) {
        return best;
    }
    const int64_t e = streams[owners[owner]].tail;
    if (e < 0 || e != (int64_t) log.size() - 1 || run < params.k_min) {
        return best;
    }
    n_max = std::min(n_max, params.n_max);
    if (n_max <= 0) {
        return best;
    }

    // occurrences of the last k_min tokens, most recent first, with the length each one matches backwards
    struct cand {
        int32_t pos;
        int32_t m;
    };
    std::vector<cand> cands;
    {
        int32_t c = head[bucket(e)];
        for (int32_t walk = 0; c >= 0 && walk < params.n_walk && (int32_t) cands.size() < params.n_cand; ++walk, c = prev[c]) {
            if (c == e) {
                continue;
            }
            int32_t m = 0;
            while (m < params.p_max && c - m >= 0 && log[c - m] != SUFFIX_SEP && log[c - m] == log[e - m]) {
                m++;
            }
            if (m >= params.k_min) {
                cands.push_back({ c, m });
            }
        }
    }
    if (cands.empty()) {
        return best;
    }

    std::vector<int32_t> ps;
    ps.reserve(cands.size());
    for (const auto & c : cands) {
        ps.push_back(c.m);
    }
    std::sort(ps.begin(), ps.end(), std::greater<int32_t>());
    ps.erase(std::unique(ps.begin(), ps.end()), ps.end());

    float   best_score = -1.0f;
    int32_t best_p     = 0;
    int32_t best_count = 0;

    std::vector<int32_t>     active, next;
    std::vector<llama_token> path;
    struct tally {
        llama_token tok;
        int32_t     cnt;
    };
    std::vector<tally> tl;

    for (const int32_t p : ps) {
        active.clear();
        for (const auto & c : cands) {
            if (c.m >= p) {
                active.push_back(c.pos);
            }
        }
        const int32_t count = (int32_t) active.size();
        const int32_t len   = std::max(1, std::min(n_max, (int32_t) (params.alpha * (float) p)));

        float d     = 1.0f;
        float score = 0.0f;
        path.clear();
        for (int32_t j = 0; j < len; ++j) {
            tl.clear();
            int32_t total = 0;
            for (const int32_t a : active) {
                // an occurrence that runs into the end of the log continues with the draft itself
                const int64_t     pos = (int64_t) a + 1 + j;
                const llama_token t   = pos <= e ? log[pos] : path[pos - e - 1];
                if (t == SUFFIX_SEP) {
                    continue;
                }
                total++;
                bool found = false;
                for (auto & x : tl) {
                    if (x.tok == t) {
                        x.cnt++;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    tl.push_back({ t, 1 });
                }
            }
            if (total == 0) {
                break;
            }
            // the most frequent token; the most recent occurrence wins a tie
            size_t ib = 0;
            for (size_t i = 1; i < tl.size(); ++i) {
                if (tl[i].cnt > tl[ib].cnt) {
                    ib = i;
                }
            }
            d *= (float) tl[ib].cnt / (float) total;
            if (params.q_half > 0.0f) {
                const float m = (float) (p + j) + params.q_count * std::log2((float) tl[ib].cnt);
                d *= params.q_max * (1.0f - std::pow(2.0f, -m / params.q_half));
            }
            if (d < params.d_min) {
                break;
            }
            const llama_token t = tl[ib].tok;
            next.clear();
            for (const int32_t a : active) {
                const int64_t pos = (int64_t) a + 1 + j;
                if ((pos <= e ? log[pos] : path[pos - e - 1]) == t) {
                    next.push_back(a);
                }
            }
            active.swap(next);
            path.push_back(t);
            score += d;
        }
        if (score > best_score) {
            best_score = score;
            best_p     = p;
            best_count = count;
            best       = path;
        }
    }

    if (info) {
        info->p      = best_p;
        info->count  = best_count;
        info->n_cand = (int32_t) cands.size();
        info->score  = best_score;
    }
    if (best_score < params.tau) {
        best.clear();
    }
    return best;
}
