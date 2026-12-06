"""marker_scan.py (flagship, 2026-12-06): % of docs per source containing placeholder / control-like markers (clean/<group>/<src>, 6000 docs each)."""
import os, re, io, json, glob, random, collections, zstandard
M = {"[br]": r"\[br\]", "_nl_": r"_nl_", "<n>": r"<n>", "$P$": r"\$P\$", "(I_M_G)": r"\(I_M_G\)", "<end>": r"<end>", "<|...|>": r"<\|[a-z_]+\|>",
     "<s></s>": r"</?s>", "[img]": r"\[img\]|\[图片\]", "html_ent": r"&(nbsp|amp|lt|gt|quot);", "user/assistant": r"(?m)^(user|assistant|USER|ASSISTANT|Human|Assistant)\s*[:：]",
     "用户/助手": r"(?m)^(用户|助手|AI助手)\s*[:：]", "As an AI": r"As an AI|作为一个?(AI|人工智能)(语言模型|助手)", "□": r"□{2,}"}
CP = {k: re.compile(v) for k, v in M.items()}
res = {}
for gdir in sorted(glob.glob("/opt/fd1t/clean/*")):
    for sdir in sorted(glob.glob(f"{gdir}/*")):
        fs = sorted(glob.glob(f"{sdir}/*.jsonl.zst"));
        if not fs: continue
        random.Random(sdir).shuffle(fs); n = 0; c = collections.Counter()
        for f in fs[:12]:
            with open(f, "rb") as fh:
                rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
                for i, l in enumerate(rd):
                    if i >= 500: break
                    try: t = json.loads(l).get("text", "")
                    except Exception: continue
                    n += 1
                    for k, p in CP.items():
                        if p.search(t): c[k] += 1
        key = os.path.relpath(sdir, "/opt/fd1t/clean"); res[key] = dict(n=n, **{k: round(100 * v / max(1, n), 2) for k, v in c.items()})
        print(key, res[key], flush=True)
json.dump(res, open("/opt/tmp/marker_scan.json", "w"), indent=1)
print("MARKER_SCAN_DONE", flush=True)
