"""peek.py (eval pod, 2026-12-06): stream the first MB of a HF dataset file (no download to disk) and dump K docs for manual reading.
Usage: peek.py OUT_TXT repo path [K] [MB]   (.jsonl, .jsonl.gz, .csv, .parquet via datasets-server rows not supported here)"""
import sys, io, json, gzip, zlib, csv, requests, random
from huggingface_hub import hf_hub_url, get_token
out, repo, path = sys.argv[1:4]; K = int(sys.argv[4]) if len(sys.argv) > 4 else 40; MB = int(sys.argv[5]) if len(sys.argv) > 5 else 24
u = hf_hub_url(repo, path, repo_type="dataset"); h = {"Authorization": f"Bearer {get_token()}"} if get_token() else {}
r = requests.get(u, headers=h, stream=True, timeout=60); r.raise_for_status()
raw = b""
for ch in r.iter_content(1 << 20):
    raw += ch
    if len(raw) >= MB << 20: break
r.close()
if path.endswith(".gz") or ".gz." in path:
    d = zlib.decompressobj(16 + zlib.MAX_WBITS); raw = d.decompress(raw)
txt = raw.decode("utf-8", "ignore"); lines = txt.split("\n")[:-1]
docs = []
if ".csv" in path:
    for row in csv.reader(io.StringIO("\n".join(lines))): docs.append(" | ".join(row))
else:
    for l in lines:
        try: j = json.loads(l)
        except Exception: continue
        t = j.get("text") or j.get("content") or j.get("段落") or json.dumps(j, ensure_ascii=False)
        if isinstance(t, list): t = json.dumps(t, ensure_ascii=False)
        docs.append(str(t) if not isinstance(t, str) else t)
random.Random(1).shuffle(docs)
with open(out, "w") as f:
    f.write(f"# {repo}/{path}  docs_in_{MB}MB={len(docs)}  avg_chars={sum(map(len, docs)) // max(1, len(docs))}\n")
    for i, t in enumerate(docs[:K]): f.write(f"##### {i} len={len(t)}\n{t[:700]}\n\n")
print(out, len(docs))
