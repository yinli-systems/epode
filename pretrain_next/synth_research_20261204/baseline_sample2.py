#!/usr/bin/env python3
"""baseline_sample2.py (FLAGSHIP pod, nice 19; 2026-12-04 22:30 Dubai): reference samples of sources we already train on, for synth_score.py.
1200 docs per source, reading a few files spread over each source's list (clean / decon text, zstd jsonl). -> /opt/tmp/synth_baseline/<name>.jsonl"""
import glob, io, json, os, random
import zstandard as zstd
O = "/opt/tmp/synth_baseline"; os.makedirs(O, exist_ok=True); rnd = random.Random(1204); N = 1200
S = {"base_fwedu4": "/opt/fd1t/clean/en_web/fineweb_edu_s4", "base_dclm": "/opt/fd1t/decon/text/en_web/dclm_hq2",
     "base_pes2o": "/opt/fd1t/clean/en_ref/pes2o", "base_mathspec": "/opt/fd1t/decon/text/math/spec_reasoning",
     "base_openstax": "/opt/fd1t/decon/text/en_ref/openstax"}
for name, d in S.items():
    fs = sorted(glob.glob(f"{d}/*.jsonl.zst")); rows = []
    for f in [fs[i] for i in sorted({0, len(fs) // 3, 2 * len(fs) // 3, len(fs) - 1})] if fs else []:
        with open(f, "rb") as fh:
            for i, line in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")):
                if i >= 3000: break
                try: x = json.loads(line)
                except Exception: continue
                if isinstance(x.get("text"), str): rows.append(dict(name=name, sub=x.get("source", d), text=x["text"]))
    rnd.shuffle(rows)
    with open(f"{O}/{name}.jsonl", "w") as f:
        for r in rows[:N]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("BASE", name, len(fs), "files", min(N, len(rows)), "docs", flush=True)
