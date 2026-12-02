import sys, json, random, zstandard as zstd, io, glob, statistics
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
for name in sys.argv[1].split(","):
    f = sorted(glob.glob(f"/opt/fd1t/clean/chat/{name}/part-*.jsonl.zst"))[0]
    L = [json.loads(l) for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8")]
    rl = [len(r["meta"]["messages"][-1]["content"]) for r in L]
    print(f"######## {name}: n={len(L)} reply chars median {int(statistics.median(rl))} p90 {sorted(rl)[int(.9*len(rl))]}")
    for r in random.sample(L, int(sys.argv[2])):
        for m in r["meta"]["messages"]:
            print(f"[{m["role"]}] {m["content"][:int(sys.argv[4]) if len(sys.argv) > 4 else 700]}")
        print("-" * 40)
