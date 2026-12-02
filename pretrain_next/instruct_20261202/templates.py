import sys, json, glob, io, collections, zstandard as zstd
for d in sorted(glob.glob("/opt/fd1t/clean/chat/instr_*")):
    pre = collections.Counter(); n = 0; phr = collections.Counter()
    for f in sorted(glob.glob(f"{d}/part-*.jsonl.zst"))[:3]:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            r = json.loads(l); a = [m["content"] for m in r["meta"]["messages"] if m["role"] == "assistant"][-1]
            pre[a[:28]] += 1; n += 1
            for p in ("请您看看以下内容是否符合您的预期", "I hope this helps", "希望对你有所帮助", "Let me know if", "如果你有任何其他问题", "Here is the code to solve this problem"):
                if p in a: phr[p] += 1
    top = [(k.replace("\n", "|"), round(100 * v / n, 1)) for k, v in pre.most_common(4)]
    print(f"{d.split('/')[-1]:20s} n={n:7d} top_prefix%={top}")
    print(f"{'':20s} phrases%={ {k[:14]: round(100 * v / n, 1) for k, v in phr.items()} }")
