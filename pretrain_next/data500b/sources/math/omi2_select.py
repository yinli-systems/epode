"""Pass 1 for OpenMathInstruct-2: download all 32 parquet files, keep per problem the <=4 shortest solutions with len<=2500 whose last \\boxed matches expected_answer.
Writes work/math/omi2_sel_<i>.json = list of row indices to keep for file i. Raw parquet files stay in raw/math/omi2 until the adapter runs (adapter deletes them)."""
import sys, os, json, hashlib, collections
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from boxed_util import last_boxed, same
RAW = "/opt/pretrain_next/data500b/raw/math/omi2"; W = "/opt/pretrain_next/data500b/work/math"
best = collections.defaultdict(list)   # problem hash -> list of (len, file, row)
stat = collections.Counter()
for i in range(32):
    f = f"data/train-{i:05d}-of-00032.parquet"
    for a in range(4):
        try: p = hf_hub_download("nvidia/OpenMathInstruct-2", f, repo_type="dataset", local_dir=RAW); break
        except Exception as e: print("retry", i, a, e, flush=True)
    t = pq.read_table(p, columns=["problem", "generated_solution", "expected_answer"])
    P, S, E = t.column("problem").to_pylist(), t.column("generated_solution").to_pylist(), t.column("expected_answer").to_pylist()
    for r in range(len(P)):
        stat["rows"] += 1; s = S[r]
        if len(s) > 2500: stat["too_long"] += 1; continue
        if not same(last_boxed(s), E[r]): stat["answer_mismatch"] += 1; continue
        h = hashlib.sha1(P[r].encode()).digest()[:10]; L = best[h]; L.append((len(s), i, r))
        if len(L) > 4: L.sort(); L.pop()
    print("file", i, dict(stat), "problems", len(best), flush=True)
sel = collections.defaultdict(list)
for L in best.values():
    for _, i, r in L: sel[i].append(r)
for i in range(32): json.dump(sorted(sel[i]), open(f"{W}/omi2_sel_{i}.json", "w"))
print("selected rows", sum(len(v) for v in sel.values()), "problems", len(best), dict(stat), flush=True)
