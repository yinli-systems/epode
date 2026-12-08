"""starcoder_audit_sample.py OUT.jsonl [N=200] - random docs from norm/code/starcoder_core (one per random shard x line), for the DATA_SPEC
200-doc read before the first code_src chunk (fix_blockers 2026-12-01). READ-ONLY. Writes id, lang/ext, stars, length, first 900 chars."""
import glob, io, json, random, sys
import zstandard as zstd
langs = sys.argv[3].split(",") if len(sys.argv) > 3 else []
fs = sorted(f for f in glob.glob("/opt/fd1t/norm/code/starcoder_core/part-*.jsonl.zst") if not langs or any(f.split("/")[-1].startswith(f"part-{l}__") for l in langs)); r = random.Random(20261201); out = []; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
r.shuffle(fs)
for f in fs[:50]:
    lines = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8").readlines()
    for l in r.sample(lines, min(4, len(lines))):
        d = json.loads(l); out.append(dict(id=d.get("id"), shard=f.split("/")[-1], meta=d.get("meta"), chars=len(d["text"]), head=d["text"][:900]))
r.shuffle(out)
with open(sys.argv[1], "w") as w:
    for x in out[:n]: w.write(json.dumps(x, ensure_ascii=False) + "\n")
print("SAMPLED", min(n, len(out)), "from", len(fs), "shards")
