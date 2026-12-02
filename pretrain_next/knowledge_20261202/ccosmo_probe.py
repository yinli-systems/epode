"""ccosmo_probe.py: download one parquet of
opencsg/chinese-cosmopedia, report fields, per-format counts / lengths / repetition (char 8-gram, same metric as chunk_qa),
formulaic openings, and print short samples per format. The raw file stays in /opt/fd1t/raw/chinese_cosmopedia_probe."""
import os, re, json, random, collections, statistics
os.environ["HF_HOME"] = "/opt/hf_home"
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
p = hf_hub_download("opencsg/chinese-cosmopedia", "data/00007.parquet", repo_type="dataset", local_dir="/opt/fd1t/raw/chinese_cosmopedia_probe")
t = pq.read_table(p); print("columns", t.column_names, "rows", t.num_rows)
rows = t.slice(0, 40000).to_pylist()
def rep(s):
    s = re.sub(r"\s", "", s); g = [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    return 0.0 if len(g) < 20 else 1 - len(set(g)) / len(g)
fk = next((k for k in ("format", "type", "style", "data_format") if k in rows[0]), None)
sk = next((k for k in ("seed_source", "source", "seed_type") if k in rows[0]), None)
tk = next((k for k in ("text", "content", "output", "generated") if k in rows[0]), None)
print("format key", fk, "seed key", sk, "text key", tk)
print("row0", json.dumps({k: (v[:200] if isinstance(v, str) else v) for k, v in rows[0].items()}, ensure_ascii=False)[:1200])
G = collections.defaultdict(list)
for r in rows: G[(r.get(fk) if fk else "?")].append(r)
for f, rs in sorted(G.items(), key=lambda x: -len(x[1])):
    L = [len(r[tk] or "") for r in rs]; R = [rep(r[tk] or "") for r in rs[:2000]]
    op = collections.Counter((r[tk] or "")[:6] for r in rs).most_common(3)
    print(f"== {f}: n={len(rs)} chars median={int(statistics.median(L))} p90={sorted(L)[int(.9*len(L))]} rep>0.3={sum(x>.3 for x in R)/len(R):.3f} top openings={op}")
    if sk: print("   seeds", collections.Counter(r.get(sk) for r in rs).most_common(5))
random.seed(3)
for f, rs in G.items():
    for r in random.sample(rs, 2): print(f"--- [{f}] {(r[tk] or '')[:420]!r}")
