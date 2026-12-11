#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Session-wide suffix drafter, after SuffixDecoding (arXiv 2411.04975).
//
// One token log per server process holds every prompt and every generated token the drafter has seen, across
// requests. The log is the corpus, and a hash chain over the grams of k_min tokens is its suffix index: every
// position links to the previous position that ends the same gram, so the occurrences of the current context's
// suffix are found most recent first, and the length of each match (the depth a suffix-tree walk would reach)
// comes from comparing backwards. That costs 8 bytes per token and O(1) per appended token.
//
// A draft is the paper's speculation path: for a pattern length p, the occurrences that match at least p tokens
// are the node N_p; the path follows the most frequent next token, D multiplies by its share C = count / total,
// and it ends at MAX_SPEC(p) = alpha * p tokens or when D falls below d_min. Every distinct p is tried and the
// path with the highest SCORE = sum of D (the expected number of accepted tokens) wins. The draft is used when
// SCORE >= tau, otherwise the caller falls back to its next drafter.
//
// One addition to the paper: with a single occurrence C is always 1, whatever the pattern length, and a 4-token
// match is right about half the time while a 16-token match is right 9 times in 10. So D also multiplies by
// q(m), a saturating function of the length matched so far (q_half = 0 gives the paper's D).
//
// Requests mostly repeat the previous prompt, so a prompt is not appended whole: the log keeps a few streams
// (the token sequences last seen), and only what follows the longest common prefix with the best stream is
// appended, behind a separator and an unindexed copy of the p_max tokens before it.

struct common_suffix_params {
    int32_t k_min      = 4;       // shortest pattern that drafts, and the indexed gram
    int32_t p_max      = 48;      // longest pattern compared
    float   alpha      = 2.0f;    // MAX_SPEC(p) = alpha * p
    int32_t n_max      = 48;      // longest draft
    int32_t n_cand     = 32;      // occurrences compared per draft, most recent first
    int32_t n_walk     = 256;     // hash chain steps per draft
    float   d_min      = 0.34f;   // the path ends when its estimated acceptance falls below this
    float   tau        = 6.0f;    // lowest score that is drafted: about what the fallback drafter gets accepted per step, or more
    float   q_half     = 4.0f;    // > 0: D also multiplies by q(m) = q_max * (1 - 2^-(m / q_half)) per token, where
    float   q_max      = 0.97f;   //      m = matched length so far + q_count * log2(occurrences that agree)
    float   q_count    = 2.0f;
    int32_t n_streams  = 8;       // token sequences kept for the prefix match
    int64_t max_tokens = 8 << 20; // the older half of the log is dropped beyond this
};

// k=..,pmax=..,alpha=..,nmax=..,cand=..,walk=..,dmin=..,tau=..,qhalf=..,qmax=..,qcount=..,streams=..,max=..
common_suffix_params common_suffix_params_parse(const char * str);

// the parameters of this process: the defaults overridden by LLAMA_SPEC_SUFFIX
const common_suffix_params & common_suffix_params_env();

// n_max of common_suffix_params_env() (also declared in common.h)
uint32_t common_speculative_suffix_n_max();

struct common_suffix_draft_info {
    int32_t p      = 0;    // pattern length of the chosen path
    int32_t count  = 0;    // occurrences that match at least p tokens
    int32_t n_cand = 0;    // occurrences compared
    float   score  = 0.0f; // sum of D over the path, also when it is below tau
};

struct common_suffix_log {
    explicit common_suffix_log(const common_suffix_params & params);

    // make tokens[0..n) (followed by `last` if has_last) the current sequence of `owner` and append what is new
    void sync(int32_t owner, const llama_token * tokens, size_t n, bool has_last = false, llama_token last = 0);

    // draft a continuation of the current sequence of `owner`; empty when no path reaches tau
    std::vector<llama_token> draft(int32_t owner, int32_t n_max, common_suffix_draft_info * info = nullptr);

    void clear();

    size_t n_tokens()   const { return log.size(); }
    size_t n_segments() const { return n_seg; }

    common_suffix_params params;

private:
    struct stream {
        std::vector<llama_token> cur; // the sequence as last synced
        int64_t  tail = -1;           // log index of cur.back() while the stream ends the log
        uint64_t used = 0;
    };

    std::vector<llama_token> log;
    std::vector<int32_t>     prev;   // previous position with the same gram bucket; -1 none, -2 not indexed
    std::vector<int32_t>     head;   // gram bucket -> last position
    std::vector<stream>      streams;
    std::vector<int32_t>     owners; // owner -> stream
    uint32_t bits  = 0;
    int32_t  run   = 0;              // tokens since the last separator
    size_t   n_seg = 0;
    uint64_t tick  = 0;

    uint32_t bucket(int64_t pos) const;
    void     push(llama_token tok, bool indexed);
    void     compact();
};
