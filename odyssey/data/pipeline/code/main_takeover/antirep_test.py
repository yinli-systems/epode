# Measure how many docs antigravity's _antirep_reason (rules_v2.py, added ~13:30 UTC) drops on top of the original rules, per source.
import glob, io, json, sys, random, collections
sys.path.insert(0, "/opt/fd1t/code")
import zstandard as zstd
import rules_v2 as R
random.seed(0)
srcs = sys.argv[1:]
for spec in srcs:
    g, s = spec.split("/")
    fs = sorted(glob.glob(f"/opt/fd1t/decon/text/{g}/{s}/part-*.jsonl.zst"))
    if not fs: print(spec, "no shards"); continue
    f = random.choice(fs); n = 0; base = 0; extra = collections.Counter(); ex = []
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
        r = json.loads(l); t = R.fix_text(r["text"], s); meta = dict(lang=r.get("lang"))
        n += 1
        if R._orig_rule_reason_v2(t, g, s, meta): base += 1; continue
        x = R._antirep_reason(t, g)
        if x:
            extra[x] += 1
            if len(ex) < 4: ex.append((x, t[:300].replace("\n", " | ")))
        if n >= 3000: break
    print(f"{spec} n={n} base_rule_drop={base/n:.3f} antirep_extra_drop={sum(extra.values())/n:.3f} {dict(extra)}")
    for x, t in ex: print("   EX", x, ":", t[:300])
