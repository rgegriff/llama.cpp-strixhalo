// CPU-only checks of the session-wide suffix drafter (common/suffix-draft.*)

#include "suffix-draft.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

typedef std::vector<llama_token> tokens_t;

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static tokens_t random_tokens(std::mt19937 & rng, size_t n) {
    tokens_t t(n);
    for (auto & x : t) {
        x = (llama_token) (rng() % 50000);
    }
    return t;
}

// feed `out` after `prompt` one token at a time, as the server does, and return the drafts' accepted tokens
static size_t generate(common_suffix_log & slog, int owner, const tokens_t & prompt, const tokens_t & out, size_t * n_gen = nullptr) {
    tokens_t ctx = prompt;
    slog.sync(owner, ctx.data(), ctx.size());
    size_t n_acc = 0;
    for (size_t i = 0; i < out.size();) {
        slog.sync(owner, ctx.data(), ctx.size(), true, out[i]);
        const tokens_t draft = slog.draft(owner, 1 << 20);
        size_t acc = 0;
        while (acc < draft.size() && i + 1 + acc < out.size() && draft[acc] == out[i + 1 + acc]) {
            acc++;
        }
        if (n_gen) {
            *n_gen += draft.size();
        }
        n_acc += acc;
        for (size_t j = i; j <= i + acc; ++j) {
            ctx.push_back(out[j]);
        }
        i += acc + 1;
    }
    return n_acc;
}

int main() {
    std::mt19937 rng(1234);
    const common_suffix_params params = common_suffix_params_parse("k=4,tau=2");

    // nothing repeats: no drafts
    {
        common_suffix_log slog(params);
        size_t n_gen = 0;
        const size_t n_acc = generate(slog, 0, random_tokens(rng, 2000), random_tokens(rng, 500), &n_gen);
        CHECK(n_gen == 0 && n_acc == 0);
    }

    // the output copies a part of the prompt: most of it is drafted
    {
        common_suffix_log slog(params);
        const tokens_t prompt = random_tokens(rng, 2000);
        const tokens_t out(prompt.begin() + 700, prompt.begin() + 1100);
        const size_t n_acc = generate(slog, 0, prompt, out);
        CHECK(n_acc > 300);
    }

    // the output of an earlier request is drafted in a later one whose prompt does not contain it
    {
        common_suffix_log slog(params);
        const tokens_t out = random_tokens(rng, 400);
        CHECK(generate(slog, 0, random_tokens(rng, 1000), out) == 0);
        const size_t n_acc = generate(slog, 0, random_tokens(rng, 1000), out);
        CHECK(n_acc > 300);
    }

    // a prompt that extends the previous one is not appended again
    {
        common_suffix_log slog(params);
        tokens_t prompt = random_tokens(rng, 5000);
        slog.sync(0, prompt.data(), prompt.size());
        const size_t n0 = slog.n_tokens();
        for (int turn = 0; turn < 10; ++turn) {
            const tokens_t more = random_tokens(rng, 100);
            prompt.insert(prompt.end(), more.begin(), more.end());
            slog.sync(0, prompt.data(), prompt.size());
        }
        CHECK(slog.n_tokens() == n0 + 1000);

        // two conversations that take turns on one slot keep a stream each
        tokens_t other = random_tokens(rng, 5000);
        for (int turn = 0; turn < 10; ++turn) {
            for (tokens_t * p : { &other, &prompt }) {
                const tokens_t more = random_tokens(rng, 100);
                p->insert(p->end(), more.begin(), more.end());
                slog.sync(0, p->data(), p->size());
            }
        }
        // 5000 + 20 * 100 new tokens, and a separator with p_max tokens of context per switch
        CHECK(slog.n_tokens() < n0 + 1000 + 5000 + 2000 + 21 * (size_t) (params.p_max + 1) + 100);
    }

    // of two continuations of one pattern the more frequent one is drafted
    {
        common_suffix_log slog(params);
        const tokens_t pat = random_tokens(rng, 8);
        const tokens_t a   = random_tokens(rng, 6);
        const tokens_t b   = random_tokens(rng, 6);
        tokens_t prompt;
        for (const tokens_t * cont : { &a, &b, &a, &a }) {
            const tokens_t fill = random_tokens(rng, 50);
            prompt.insert(prompt.end(), fill.begin(), fill.end());
            prompt.insert(prompt.end(), pat.begin(), pat.end());
            prompt.insert(prompt.end(), cont->begin(), cont->end());
        }
        const tokens_t fill = random_tokens(rng, 50);
        prompt.insert(prompt.end(), fill.begin(), fill.end());
        prompt.insert(prompt.end(), pat.begin(), pat.end() - 1);
        slog.sync(0, prompt.data(), prompt.size(), true, pat.back());
        common_suffix_draft_info info;
        const tokens_t draft = slog.draft(0, 48, &info);
        CHECK(info.count == 4);
        CHECK(!draft.empty() && draft[0] == a[0]);
    }

    // a period-3 run continues with itself
    {
        common_suffix_log slog(params);
        tokens_t prompt = random_tokens(rng, 100);
        for (int i = 0; i < 30; ++i) {
            prompt.push_back(7 + i % 3);
        }
        slog.sync(0, prompt.data(), prompt.size());
        const tokens_t draft = slog.draft(0, 48);
        CHECK(draft.size() >= 6);
        for (size_t i = 0; i < draft.size(); ++i) {
            CHECK(draft[i] == (llama_token) (7 + i % 3));
        }
    }

    // the log stays bounded and keeps drafting from what it kept
    {
        common_suffix_log slog(common_suffix_params_parse("k=4,tau=2,max=65536"));
        tokens_t out;
        for (int r = 0; r < 200; ++r) {
            out = random_tokens(rng, 300);
            generate(slog, 0, random_tokens(rng, 1000), out);
            CHECK(slog.n_tokens() <= 65536 + 1400);
        }
        CHECK(generate(slog, 0, random_tokens(rng, 1000), out) > 200);
    }

    if (n_fail == 0) {
        printf("test-suffix-draft: all checks passed\n");
    }
    return n_fail == 0 ? 0 : 1;
}
