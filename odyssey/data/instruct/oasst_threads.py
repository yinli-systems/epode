#!/usr/bin/env python3
"""oasst_threads.py - OpenAssistant oasst2 message table -> one conversation per tree: start at the root prompt, then follow the
best-ranked (rank 0), reviewed, non-deleted, non-synthetic reply at each step. English and Chinese trees only. Human-written.
usage: oasst_threads.py IN.parquet [...] OUT.jsonl"""
import sys, json, collections
import pyarrow.parquet as pq
rows = []
for p in sys.argv[1:-1]: rows += pq.read_table(p).to_pylist()
kids = collections.defaultdict(list); byid = {}
for r in rows:
    byid[r["message_id"]] = r
    if r.get("parent_id"): kids[r["parent_id"]].append(r)
def good(r): return not r.get("deleted") and r.get("review_result") is not False and not r.get("synthetic")
n = 0
with open(sys.argv[-1], "w") as f:
    for r in rows:
        if r.get("parent_id") or r.get("lang") not in ("en", "zh") or not good(r): continue
        msgs, cur = [], r
        while cur is not None:
            msgs.append(dict(role="user" if cur["role"] == "prompter" else "assistant", content=cur["text"]))
            ch = [c for c in kids.get(cur["message_id"], []) if good(c)]
            if not ch: break
            ranked = [c for c in ch if c.get("rank") is not None]
            cur = min(ranked, key=lambda c: c["rank"]) if ranked else (ch[0] if cur["role"] == "assistant" else None)
            if cur is not None and cur["role"] == "prompter" and not ranked and len(ch) > 1: cur = ch[0]
        while msgs and msgs[-1]["role"] != "assistant": msgs.pop()
        if len(msgs) >= 2: f.write(json.dumps(dict(id=r["message_id"], lang=r["lang"], messages=msgs), ensure_ascii=False) + "\n"); n += 1
print("threads", n)
