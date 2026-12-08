"""Scan common-pile/stackv2_edu_filtered shards (read-only, on /workspace) -> per-shard stats JSON (language x int_score, bytes, licenses, stars)."""
import gzip, json, sys, os, collections
src, out = sys.argv[1], sys.argv[2]
st = collections.defaultdict(lambda: [0, 0])   # key "lang|int|lic_type" -> [docs, bytes]
stars = collections.Counter(); n = 0
flags = collections.Counter()
with gzip.open(src, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        d = json.loads(line); m = d["metadata"]; n += 1
        k = f'{m["language"]}|{d["int_score"]}|{m["license_type"]}'
        s = st[k]; s[0] += 1; s[1] += m["length_bytes"]
        stars["ge20" if m["star_events_count"] >= 20 else "ge5" if m["star_events_count"] >= 5 else "lt5"] += 1
        if m["is_generated"]: flags["generated"] += 1
        if m["is_vendor"]: flags["vendor"] += 1
json.dump(dict(shard=os.path.basename(src), n=n, st=st, stars=stars, flags=flags), open(out, "w"))
