"""prof_filter.py SAMPLE.jsonl.zst N GROUP: cProfile filter_one over the first N docs; prints MB/s and top functions; writes decisions to SAMPLE.N.decisions.jsonl"""
import sys, os, io, json, time, cProfile, pstats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline", "lib"))
import zstandard as zstd, itertools
import filter_docs as F
p, n, g = sys.argv[1], int(sys.argv[2]), sys.argv[3]
recs = [json.loads(l) for l in itertools.islice(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8"), n)]
for r in recs: r["group"] = g
F.LID.load(); seen = set(); dec = []
def go():
    for r in recs:
        mode = F.pick_mode(r, "auto", r.get("source", ""))
        out = F.filter_one(dict(r), mode, seen)
        import hashlib; dec.append([out[0], hashlib.md5(out[2].encode()).hexdigest()[:12]])
mb = sum(len(r["text"].encode()) for r in recs) / 1e6
t = time.time(); cProfile.run("go()", "/tmp/prof.out"); dt = time.time() - t
print(f"{g}: {len(recs)} docs {mb:.1f} MB {dt:.1f}s -> {mb/dt:.2f} MB/s (profiled)")
pstats.Stats("/tmp/prof.out").sort_stats("cumulative").print_stats(18)
json.dump(dec, open(p + f".{n}.decisions.json", "w"))
