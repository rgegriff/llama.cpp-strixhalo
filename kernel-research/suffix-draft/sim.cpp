// Offline simulator of the session-wide suffix drafter (common/suffix-draft.*) against recorded generations.
//
// Input: one JSON object per line, {"label": str, "prompt": [token ids], "out": [token ids]}, in the order the
// server saw the requests. Every request is replayed on one slot: the prompt is given to the drafter, then the
// recorded output is walked the way the server's speculative loop would walk it. A draft is accepted up to its
// first token that differs from the recording, and the target adds one token of its own per step. A step that
// gets no draft from the arm under test is charged to the draft model: it advances 1 + --dm-acc tokens.
//
// --per-request and --per-session empty the log at every request / when the session field changes (ablations of
// the session-wide log).
//
// Arms: suffix (this drafter), ngram (the algorithm of common_ngram_simple_draft), none (draft model only).
//
//   g++ -O2 -std=c++17 -I ../../include -I ../../ggml/include -I ../../common -I ../../vendor sim.cpp ../../common/suffix-draft.cpp -o sim
//   ./sim --arm suffix --sfx k=4,alpha=2,tau=3 tokens.jsonl

#include "suffix-draft.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using json = nlohmann::json;
typedef std::vector<llama_token> tokens_t;

// same search as common_ngram_simple_draft (common/ngram-map.cpp)
static tokens_t ngram_simple_draft(size_t size_n, size_t size_m, const tokens_t & tokens, llama_token sampled) {
    const size_t cur_len = tokens.size();
    tokens_t draft;
    if (cur_len <= size_n + size_m + 1) {
        return draft;
    }
    tokens_t pattern;
    for (size_t j = cur_len - size_n + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled);
    size_t match_pos = 0;
    for (size_t j = cur_len - size_n - 1; j > 0; --j) {
        bool match = true;
        for (size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft;
    }
    const size_t copy_max = std::min(size_m, cur_len - (match_pos + size_n));
    if (copy_max < size_n) {
        return draft;
    }
    for (size_t j = 0; j < copy_max; ++j) {
        draft.push_back(tokens[match_pos + size_n + j]);
    }
    return draft;
}

struct stats {
    long requests = 0, tokens = 0, steps = 0, steps_arm = 0, steps_dm = 0;
    long gen = 0, acc = 0, full = 0, zero = 0;
    double ms = 0;
};

int main(int argc, char ** argv) {
    std::string arm = "suffix", sfx, dump, filter, input;
    int  h2_c0 = 0, h2_cmax = 0, dm_acc = 3, ng_n = 16, ng_m = 48, max_ctx = 0;
    bool per_request = false, per_session = false, by_label = false;
    std::string session_last;
    double ms_base = 35.0, ms_tok = 5.0, ms_dm = 14.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if      (a == "--arm")         { arm = val(); }
        else if (a == "--sfx")         { sfx = val(); }
        else if (a == "--h2")          { sscanf(val().c_str(), "%d,%d", &h2_c0, &h2_cmax); }
        else if (a == "--dm-acc")      { dm_acc = atoi(val().c_str()); }
        else if (a == "--ngram")       { sscanf(val().c_str(), "%d,%d", &ng_n, &ng_m); }
        else if (a == "--max-ctx")     { max_ctx = atoi(val().c_str()); }
        else if (a == "--per-request") { per_request = true; }
        else if (a == "--per-session") { per_session = true; }
        else if (a == "--by-label")    { by_label = true; }
        else if (a == "--dump")        { dump = val(); }
        else if (a == "--filter")      { filter = val(); }
        else if (a == "--cost")        { sscanf(val().c_str(), "%lf,%lf,%lf", &ms_base, &ms_tok, &ms_dm); }
        else                           { input = a; }
    }
    if (input.empty()) {
        fprintf(stderr, "usage: sim [--arm suffix|ngram|none] [--sfx k=..,alpha=..] [--h2 c0,cmax] [--dm-acc N] [--ngram n,m]\n"
                        "           [--per-request] [--per-session] [--by-label] [--max-ctx N] [--filter label-prefix] [--dump file] tokens.jsonl\n");
        return 1;
    }

    common_suffix_log slog(common_suffix_params_parse(sfx.empty() ? nullptr : sfx.c_str()));
    FILE * fd = dump.empty() ? nullptr : fopen(dump.c_str(), "w");

    stats all;
    std::map<std::string, stats> per;
    int cap = h2_c0;

    std::ifstream in(input);
    std::string line;
    while (std::getline(in, line)) {
        const json d = json::parse(line);
        const std::string label = d.value("label", "");
        if (!filter.empty() && label.rfind(filter, 0) != 0) {
            continue;
        }
        const tokens_t prompt = d["prompt"].get<tokens_t>();
        const tokens_t out    = d["out"].get<tokens_t>();
        if (out.empty() || (max_ctx > 0 && (int) (prompt.size() + out.size()) > max_ctx)) {
            continue;
        }

        stats s;
        s.requests = 1;
        s.tokens   = (long) out.size();

        tokens_t ctx = prompt;
        if (arm == "suffix") {
            const std::string session = d.value("session", "");
            if (per_request || (per_session && session != session_last)) {
                slog.clear();
            }
            session_last = session;
            slog.sync(0, ctx.data(), ctx.size());
        }

        size_t i = 0;
        while (i < out.size()) {
            // ctx = prompt + out[0..i), out[i] is the token sampled last
            tokens_t draft;
            common_suffix_draft_info info;
            if (arm == "suffix") {
                slog.sync(0, ctx.data(), ctx.size(), true, out[i]);
                draft = slog.draft(0, 1 << 20, &info);
            } else if (arm == "ngram") {
                draft = ngram_simple_draft(ng_n, ng_m, ctx, out[i]);
            }
            if (h2_c0 > 0 && (int) draft.size() > cap) {
                draft.resize(cap);
            }

            size_t acc = 0;
            const size_t rem = out.size() - i - 1;
            s.steps++;
            if (!draft.empty()) {
                while (acc < draft.size() && acc < rem && draft[acc] == out[i + 1 + acc]) {
                    acc++;
                }
                s.steps_arm++;
                s.gen  += (long) draft.size();
                s.acc  += (long) acc;
                s.full += acc == draft.size();
                s.zero += acc == 0;
                s.ms   += ms_base + ms_tok * (double) (1 + draft.size());
                if (h2_c0 > 0) {
                    cap = acc >= draft.size() ? std::min(h2_cmax, 2 * cap) : h2_c0;
                }
                if (fd) {
                    fprintf(fd, "%s\t%d\t%d\t%d\t%.3f\t%zu\t%zu\t%zu\n", label.c_str(), info.p, info.count, info.n_cand, info.score, draft.size(), acc, rem);
                }
            } else {
                acc = std::min<size_t>(arm == "off" ? 0 : dm_acc, rem);
                s.steps_dm++;
                s.ms += ms_base + ms_tok * 8.0 + ms_dm;
            }
            for (size_t j = i; j <= i + acc && j < out.size(); ++j) {
                ctx.push_back(out[j]);
            }
            i += acc + 1;
        }

        for (stats * t : { &all, &per[label] }) {
            t->requests += s.requests; t->tokens += s.tokens; t->steps += s.steps; t->steps_arm += s.steps_arm; t->steps_dm += s.steps_dm;
            t->gen += s.gen; t->acc += s.acc; t->full += s.full; t->zero += s.zero; t->ms += s.ms;
        }
    }
    if (fd) {
        fclose(fd);
    }

    auto print = [&](const std::string & name, const stats & s) {
        printf("%-28s req %4ld tok %7ld steps %6ld (arm %5ld dm %6ld) arm: gen %6ld acc %6ld = %5.1f%% full %5ld zero %5ld | tok/step %5.2f est ms/tok %5.1f | arm share of tokens %4.1f%%\n",
               name.c_str(), s.requests, s.tokens, s.steps, s.steps_arm, s.steps_dm, s.gen, s.acc, s.gen ? 100.0 * s.acc / s.gen : 0.0, s.full, s.zero,
               s.steps ? (double) s.tokens / s.steps : 0.0, s.tokens ? s.ms / s.tokens : 0.0, s.tokens ? 100.0 * (s.acc + s.steps_arm) / s.tokens : 0.0);
    };
    if (by_label) {
        for (const auto & it : per) {
            print(it.first, it.second);
        }
    }
    print("ALL " + arm, all);
    if (arm == "suffix") {
        printf("log: %zu tokens in %zu segments\n", slog.n_tokens(), slog.n_segments());
    }
    return 0;
}
