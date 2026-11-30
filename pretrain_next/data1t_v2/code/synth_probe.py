#!/usr/bin/env python3
"""synth_probe.py - sample candidate synthetic corpora straight from HF parquet (range reads, no full download).
Input: TSV repo \t subset \t path_in_repo \t size (3 shards per subset, picked offline from the repo file list).
Per shard: read parquet footer, pick the smallest of the first 4 row groups (skip if > MAXMB compressed), 10 random rows.
Writes /opt/fd1t/audit_synth/<repo>__<subset>.jsonl (text cut to 30k chars) and prints one stats line per subset.
HF token comes from the usual cache/env (never printed). 4 subsets in parallel."""
import collections, json, os, random, re, statistics, sys
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
OUT = "/opt/fd1t/audit_synth"; os.makedirs(OUT, exist_ok=True)
MAXMB = int(os.environ.get("PROBE_MAXMB", "700"))
TEXT_KEYS = ("text", "content", "messages", "conversations", "conversation", "response", "output")


def to_text(row):
    for k in TEXT_KEYS:
        v = row.get(k)
        if isinstance(v, str) and v: return v
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return "\n".join(f"<{m.get('role', m.get('from', ''))}> {m.get('content', m.get('value', ''))}" for m in v)
    return "\n".join(f"[{k}] {v}" for k, v in row.items() if isinstance(v, str) and len(v) > 40)


def probe(repo, sub, paths):
    fs = HfFileSystem(); rnd = random.Random(hash((repo, sub)) & 0xffff); rows = []; notes = []
    for p in paths:
        try:
            with fs.open(f"datasets/{repo}/{p}", "rb", block_size=32 << 20) as fh:
                pf = pq.ParquetFile(fh); m = pf.metadata
                sizes = [(sum(m.row_group(i).column(j).total_compressed_size for j in range(m.row_group(i).num_columns)), i) for i in range(min(4, m.num_row_groups))]
                mb, i = min(sizes)
                if mb > MAXMB * 1e6: notes.append(f"skip rg {mb / 1e6:.0f}MB"); continue
                t = pf.read_row_group(i).to_pylist()
        except Exception as e:
            notes.append(f"ERR {type(e).__name__} {str(e)[:80]}"); continue
        for r in rnd.sample(t, min(10, len(t))):
            r = {k: (v if isinstance(v, (str, int, float, list, dict)) or v is None else str(v)) for k, v in r.items()}
            r["_text"] = to_text(r)[:30000]; r["_file"] = p
            for k in TEXT_KEYS: r.pop(k, None)
            rows.append(r)
    fn = f"{OUT}/{repo.replace('/', '__')}__{sub.replace('/', '_')}.jsonl"
    with open(fn, "w") as fo:
        for r in rows: fo.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    if not rows: return f"{repo}:{sub} NO ROWS {notes}"
    T = [r["_text"] for r in rows]; L = [len(t) for t in T]
    think = sum(bool(re.search(r"<think>|</think>|\bWait[,.]|\bHmm\b|Let me (?:double-)?check|Actually,? ", t)) for t in T)
    cjk = statistics.mean(len(re.findall(r"[一-鿿]", t)) / max(1, len(t)) for t in T)
    meta = [k for k in rows[0] if not k.startswith("_")][:10]
    return (f"{repo}:{sub} n={len(rows)} med_chars={int(statistics.median(L))} p90={sorted(L)[max(0, int(.9 * len(L)) - 1)]} "
            f">3500={sum(l > 3500 for l in L)} thinkish={think} cjk={cjk:.2f} meta={meta} {notes if notes else ''}")


if __name__ == "__main__":
    g = collections.OrderedDict()
    for l in open(sys.argv[1]):
        if not l.strip(): continue
        repo, sub, p, _ = l.rstrip("\n").split("\t"); g.setdefault((repo, sub), []).append(p)
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(probe, repo, sub, ps) for (repo, sub), ps in g.items()]
        for f in futs:
            try: print(f.result(), flush=True)
            except Exception as e: print("FAIL", type(e).__name__, str(e)[:200], flush=True)
