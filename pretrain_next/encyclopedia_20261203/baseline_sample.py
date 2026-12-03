#!/usr/bin/env python3
"""baseline_sample.py (FLAGSHIP pod, nice 19; 2026-12-03 11:25Z): reference samples from sources already in our pipeline, so the pilot
compares candidates against what we train on. 1500 docs per source from decon/text (filtered + decontaminated text), reading files spread
over each source's list. -> /opt/tmp/know_baseline/<name>.jsonl {name, sub, title, text}"""
import glob, io, json, os, random
import zstandard as zstd
O = "/opt/tmp/know_baseline"; os.makedirs(O, exist_ok=True); rnd = random.Random(1203); N = 1500
S = {"base_finewiki_en": "en_ref/finewiki_en", "base_txt360_phil": "en_ref/txt360_phil", "base_freelaw": "en_ref/txt360_freelaw",
     "base_pol_law": "en_ref/pol_law", "base_nemohq": "en_web/nemotron_cc_v1_hq", "base_cci4_zh": "zh/cci4_zh_high", "base_ccosmo_zh": "zh/ccosmo_zh_textbook"}
for name, src in S.items():
    fs = sorted(glob.glob(f"/opt/fd1t/decon/text/{src}/*.jsonl.zst")); rows = []
    for f in [fs[i] for i in sorted({0, len(fs) // 3, 2 * len(fs) // 3, len(fs) - 1})] if fs else []:
        with open(f, "rb") as fh:
            for i, line in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")):
                if i >= 4000: break
                d = json.loads(line); rows.append(dict(name=name, sub=d.get("source", src), title=d.get("title"), text=d.get("text", "")))
    rnd.shuffle(rows)
    with open(f"{O}/{name}.jsonl", "w") as f:
        for r in rows[:N]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("BASE", name, min(N, len(rows)), flush=True)
