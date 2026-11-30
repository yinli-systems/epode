# profile filter_docs.filter_one in-process on a sample shard: prof_filter.py SHARD MODE SOURCE
import cProfile, pstats, sys, json, io
sys.path.insert(0, "/opt/fd1t/code/pipeline"); sys.path.insert(0, "/opt/fd1t/code/pipeline/lib")
import filter_docs as F
import zstandard as zstd
path, mode, source = sys.argv[1], sys.argv[2], sys.argv[3]
recs = [json.loads(l) for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")][:1500]
F.filter_one(recs[0], F.pick_mode(recs[0], mode, source), set())   # warm (loads fastText)
seen = set(); pr = cProfile.Profile(); pr.enable()
for r in recs:
    F.filter_one(r, F.pick_mode(r, mode, source), seen)
pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(22)
