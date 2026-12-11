"""Replay recorded multi-turn conversations against a llama-server, greedy, and record speed and outputs.

Input transcripts: the JSON lines prep_tokens.py reads. Every recorded request of the chosen sessions is sent
again with its recorded messages and tools (so every arm gets the same prompts whatever it generated before),
temperature 0, seed 1, not streamed.

  replay.py URL OUT_DIR LABEL SESSIONS IN.jsonl [IN.jsonl ...]     # SESSIONS: comma separated label values
  replay.py --compare OUT_DIR LABEL_A LABEL_B                      # speed, acceptance, output identity

  replay.py --margins OUT_DIR LABEL_A LABEL_B                      # needs runs made with REPLAY_LOGPROBS=1

Writes OUT_DIR/LABEL.jsonl: one row per request with the server timings and the generated message.

--margins: for every request whose token streams differ, the first token that differs and the log-probabilities
run A gave to its own token and to the token run B chose there. Speculative decoding only changes how many
tokens the target verifies per batch; where the backend's results depend on the batch size, a near-tie flips.
"""
import hashlib, json, os, sys, time, urllib.request
from pathlib import Path

MAX_TOKENS = 4096
LOGPROBS = bool(os.environ.get("REPLAY_LOGPROBS"))  # also record the per-token top-3 log-probabilities


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def run(url, out_dir, label, sessions, inputs):
    recs = {}
    for path in inputs:
        for line in open(path):
            d = json.loads(line)
            if d.get("status") == 200 and (d.get("request") or {}).get("messages") and d.get("label") in sessions:
                recs.setdefault(d["label"], []).append(d)
    out = Path(out_dir) / f"{label}.jsonl"
    with open(out, "w") as fo:
        for s in sessions:
            for i, d in enumerate(recs.get(s, [])):
                rq = d["request"]
                body = {"messages": rq["messages"], "temperature": 0, "seed": 1, "stream": False,
                        "max_tokens": min(int(rq.get("params", {}).get("max_tokens") or MAX_TOKENS), MAX_TOKENS)}
                if rq.get("tools"):
                    body["tools"] = rq["tools"]
                if LOGPROBS:
                    body["logprobs"] = True
                    body["top_logprobs"] = 3
                t0 = time.time()
                r = post(url.rstrip("/") + "/v1/chat/completions", body)
                wall = time.time() - t0
                m = r["choices"][0]["message"]
                gen = {"reasoning_content": m.get("reasoning_content") or "", "content": m.get("content") or "",
                       "tool_calls": [c.get("function") for c in m.get("tool_calls") or []]}
                t = r.get("timings", {})
                row = {"session": s, "i": i, "wall": round(wall, 3), "finish": r["choices"][0].get("finish_reason"),
                       "sha": hashlib.sha256(json.dumps(gen, sort_keys=True).encode()).hexdigest()[:16],
                       "timings": t, "gen": gen}
                if LOGPROBS:
                    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
                    row["logprobs"] = [[x.get("token"), round(x.get("logprob", 0), 4),
                                        [[y.get("token"), round(y.get("logprob", 0), 4)] for y in x.get("top_logprobs") or []]] for x in lp]
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                print(f"{label} {s} #{i}: prompt {t.get('cache_n', 0)}+{t.get('prompt_n', 0)} gen {t.get('predicted_n')} "
                      f"{t.get('predicted_per_second', 0):.1f} tok/s draft {t.get('draft_n_accepted')}/{t.get('draft_n')}", flush=True)


def load(out_dir, label):
    return [json.loads(l) for l in open(Path(out_dir) / f"{label}.jsonl")]


def summary(rows):
    n = sum(r["timings"].get("predicted_n", 0) for r in rows)
    ms = sum(r["timings"].get("predicted_ms", 0) for r in rows)
    dn = sum(r["timings"].get("draft_n", 0) for r in rows)
    da = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
    pms = sum(r["timings"].get("prompt_ms", 0) for r in rows)
    return {"requests": len(rows), "tokens": n, "decode_s": round(ms / 1000, 1), "tok_s": round(1000 * n / ms, 2) if ms else 0,
            "draft_n": dn, "draft_acc": da, "acceptance": round(da / dn, 3) if dn else 0, "steps": n - da,
            "tok_per_step": round(n / (n - da), 2) if n > da else 0, "prompt_s": round(pms / 1000, 1)}


def compare(out_dir, la, lb):
    a, b = load(out_dir, la), load(out_dir, lb)
    print(la, summary(a))
    print(lb, summary(b))
    same = [x for x, y in zip(a, b) if x["sha"] == y["sha"]]
    print(f"identical outputs: {len(same)}/{min(len(a), len(b))} requests")
    # speed over the requests whose outputs are identical: the same tokens were decoded by both
    sa = summary(same)
    sb = summary([y for x, y in zip(a, b) if x["sha"] == y["sha"]])
    print(f"on the identical requests: {la} {sa['tok_s']} tok/s, {lb} {sb['tok_s']} tok/s over {sa['tokens']} tokens")
    for x, y in zip(a, b):
        if x["sha"] != y["sha"]:
            ta, tb = json.dumps(x["gen"], sort_keys=True), json.dumps(y["gen"], sort_keys=True)
            k = next((i for i, (c, e) in enumerate(zip(ta, tb)) if c != e), min(len(ta), len(tb)))
            print(f"  differ: {x['session']} #{x['i']}: first difference at char {k} of {len(ta)}/{len(tb)}, "
                  f"tokens {x['timings'].get('predicted_n')}/{y['timings'].get('predicted_n')}")


def margins(out_dir, la, lb):
    a, b = load(out_dir, la), load(out_dir, lb)
    n_same = n_diff = n_top = 0
    gaps = []
    for x, y in zip(a, b):
        ta, tb = x.get("logprobs") or [], y.get("logprobs") or []
        k = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p[0] != q[0]), None)
        if k is None:
            n_same += 1
            continue
        n_diff += 1
        own, other = ta[k], tb[k][0]
        alt = next((lp for tok, lp in own[2] if tok == other), None)
        if alt is not None:
            n_top += 1
            gaps.append(own[1] - alt)
        print(f"  {x['session']} #{x['i']}: token {k} of {len(ta)}/{len(tb)}: A logprob {own[1]:.3f}, "
              + (f"B's token {alt:.3f} in A (gap {own[1] - alt:.3f})" if alt is not None else "B's token not in A's top 3")
              + f"; B logprob of its token {tb[k][1]:.3f}")
    print(f"{n_same} requests with the same token stream, {n_diff} differ; in {n_top} the other run's token is in the top 3")
    if gaps:
        gaps.sort()
        print(f"log-probability gap at the first difference: median {gaps[len(gaps) // 2]:.3f}, max {gaps[-1]:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "--margins":
        margins(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5:])
