"""zh_rule_hits.py (flagship): which exact terms make zh_clean_v3 drop docs; prints term counts per reason + 2 context snippets per term."""
import sys, io, json, glob, random, collections, zstandard
sys.path.insert(0, "/opt/tmp"); import zh_clean_v3 as Z
P = {"gambling": Z.GAMBLE, "pseudo_health": Z.PSEUDO, "fortune": Z.FORTUNE, "adult": Z.ADULT}
cnt = collections.defaultdict(collections.Counter); ctx = collections.defaultdict(list)
for src in ["cci4_zh_high", "ultrafineweb_zh", "cci3_hq", "zh_classical_daizhige", "zh_tcm_pretrain"]:
    fs = sorted(glob.glob(f"/opt/fd1t/clean/zh/{src}/*.jsonl.zst")); random.Random("ce" + src).shuffle(fs); n = 0
    for f in fs[:40]:
        with open(f, "rb") as fh:
            rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for i, l in enumerate(rd):
                if i >= 500: break
                t = Z.repair(json.loads(l).get("text", "")); n += 1; k, why = Z.verdict(t, src)
                if k: continue
                for m in P[why].finditer(t):
                    w = m.group(0); cnt[why][w] += 1
                    if sum(1 for x in ctx[(why, w)]) < 2: ctx[(why, w)].append(f"{src}: …{t[max(0, m.start() - 30):m.end() + 30]}…".replace("\n", " "))
        if n >= 20000: break
for why, c in cnt.items():
    print("=====", why)
    for w, v in c.most_common(25): print(f"  {w} x{v} |", " || ".join(ctx[(why, w)]))
