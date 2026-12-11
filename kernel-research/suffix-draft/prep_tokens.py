"""Tokenize recorded chat transcripts for sim.cpp.

Input: JSON lines, one per request, with {"session", "label", "ts", "status", "request": {"messages", "tools",
"params"}, "response": {"content", "reasoning_content", "tool_calls"}, "timings"}.

Needs a llama-server with the target model's vocab and chat template (a CPU-only one is enough:
--device none -ngl 0 --no-warmup). For every request it renders the prompt with /apply-template and the reply
the way the next turn renders it (reasoning, content and tool calls in the model's own markup), then tokenizes
both. Output: one JSON line per request {session, label, ts, prompt, out, timings}.

  prep_tokens.py URL OUT.jsonl IN.jsonl [IN.jsonl ...]
"""
import json, re, sys, urllib.request, urllib.error

URL = ""
SENT = "ZZZQSENTINEL"


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=600).read())
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300]}


def tok(s):
    return post("/tokenize", {"content": s, "parse_special": True, "add_special": True})["tokens"]


def main(out, ins):
    n = bad = 0
    with open(out, "w") as fo:
        for path in ins:
            for line in open(path):
                d = json.loads(line)
                rq = d.get("request") or {}
                if d.get("status") != 200 or not rq.get("messages") or not d.get("response"):
                    continue
                m, t, rs = rq["messages"], rq.get("tools"), d["response"]
                base = {"messages": m}
                if t:
                    base["tools"] = t
                a = post("/apply-template", base)
                am = {"role": "assistant", "content": rs.get("content") or ""}
                if rs.get("reasoning_content"):
                    am["reasoning_content"] = rs["reasoning_content"]
                if rs.get("tool_calls"):
                    am["tool_calls"] = rs["tool_calls"]
                b = post("/apply-template", dict(base, messages=m + [am, {"role": "user", "content": SENT}]))
                if "error" in a or "error" in b or not b["prompt"].startswith(a["prompt"]):
                    bad += 1
                    continue
                a, b = a["prompt"], b["prompt"]
                gen = b[len(a):b.rindex(SENT)]
                gen = re.sub(r"(<\|[a-z_]+\|>)+$", "", gen)  # end of turn + the sentinel's turn header
                ta = tok(a)
                tb = tok(a + gen)
                to = tb[len(ta):] if tb[:len(ta)] == ta else tok(gen)[1:]
                fo.write(json.dumps({"session": d.get("session"), "label": d.get("label"), "ts": d.get("ts"),
                                     "temperature": rq.get("params", {}).get("temperature"),
                                     "prompt": ta, "out": to, "timings": d.get("timings")}) + "\n")
                n += 1
    print(f"{n} requests tokenized, {bad} skipped", file=sys.stderr)


if __name__ == "__main__":
    URL = sys.argv[1].rstrip("/")
    main(sys.argv[2], sys.argv[3:])
