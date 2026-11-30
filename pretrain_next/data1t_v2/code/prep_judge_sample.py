"""Stratified judge sample for data1t. Args: OUT N_PER_SOURCE then SPEC lines 'key|group|source|glob' on stdin.
Reads .jsonl.zst / .jsonl.gz (candidates documents.jsonl.gz) / .parquet; <= first 6 files per source, reservoir sample.
Writes OUT/<key>/part-000.jsonl rows {id,lang,group,source,bin,prompt} (same format as teacher_label prep)."""
import sys, os, glob, json, gzip, io, random
sys.path.insert(0, os.path.dirname(__file__))
from teacher_label_data1t import RUBRIC, view, bin_of
import zstandard as zstd
def lines(f):
    if f.endswith(".zst"):
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8", errors="replace")
    elif f.endswith(".gz"):
        yield from io.TextIOWrapper(gzip.open(f), encoding="utf-8", errors="replace")
    elif f.endswith(".jsonl"):
        yield from open(f, encoding="utf-8", errors="replace")
    elif f.endswith(".parquet"):
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=None):
            for r in b.to_pylist(): yield json.dumps(r, default=str)
out, n = sys.argv[1], int(sys.argv[2]); rng = random.Random(29)
for spec in sys.stdin:
    if not spec.strip(): continue
    key, g, s, pat = spec.strip().split("|")
    files = sorted(glob.glob(pat)); rng.shuffle(files); res = []; seen = 0
    for f in files[:6]:
        for l in lines(f):
            r = json.loads(l); t = r.get("text") or r.get("content") or ""
            if len(t) < 100: continue
            seen += 1
            if len(res) < n: res.append(r)
            else:
                j = rng.randrange(seen)
                if j < n: res[j] = r
            if seen > n * 4: break
        if seen > n * 4: break
    os.makedirs(f"{out}/{key}", exist_ok=True)
    with open(f"{out}/{key}/part-{g}__{s}.jsonl", "w") as fo:
        for i, r in enumerate(res):
            t = r.get("text") or r.get("content")
            fo.write(json.dumps(dict(id=str(r.get("id") or r.get("doc_id") or f"{s}:{i}"), lang=key, group=g, source=s, bin=bin_of(r),
                                     prompt=RUBRIC[key] + "\n\n<document>\n" + view(t) + "\n</document>"), ensure_ascii=False) + "\n")
    print("PREP", key, g, s, len(res), flush=True)
