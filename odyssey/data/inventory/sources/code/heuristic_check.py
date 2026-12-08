"""Supplementary (NOT a replacement for reading): on a random sample of N docs of a norm source, report python ast.parse failure rate, docs with a single line repeated >= 30 times,
docs not ending with a newline-terminated line, and the language/bytes distribution. usage: heuristic_check.py DIR N SEED"""
import sys, glob, random, ast, collections, json
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
d, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); rnd = random.Random(seed)
files = sorted(glob.glob(d + "/*.jsonl.zst")); rnd.shuffle(files); S = []
per = max(1, N // max(1, min(len(files), 40)))
for f in files[:40]:
    k = 0
    for r in read_shard(f):
        if rnd.random() < 0.01 or k < 0: S.append(r); k += 1
        if k >= per: break
S = S[:N]; c = collections.Counter(); langs = collections.Counter()
for r in S:
    t = r["text"]; langs[r["lang"]] += 1
    if r["lang"] == "code:python":
        c["py_n"] += 1
        try: ast.parse(t)
        except Exception: c["py_ast_fail"] += 1
    lines = [l for l in t.split("\n") if len(l.strip()) > 8]
    if lines and collections.Counter(lines).most_common(1)[0][1] >= 30: c["repeat_line_ge30"] += 1
    if not t.endswith("\n"): c["no_final_newline"] += 1
print(len(S), dict(c), dict(langs.most_common(12)))
