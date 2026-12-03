#!/usr/bin/env python3
"""hf_meta.py ID....
For each public HF dataset: license, gated flag, total size of its files (tree API, recursive), file count by top folder, card summary."""
import json, sys, urllib.request, collections, re
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "hf-meta-check"}), timeout=40) as r: return json.load(r)
for i in sys.argv[1:]:
    try:
        m = get(f"https://huggingface.co/api/datasets/{i}")
        cd = m.get("cardData") or {}
        T = get(f"https://huggingface.co/api/datasets/{i}/tree/main?recursive=true&expand=false")
        files = [x for x in T if x.get("type") == "file"]
        tot = sum(x.get("size", 0) for x in files); by = collections.Counter()
        for x in files: by[x["path"].split("/")[0] if "/" in x["path"] else "(root)"] += x.get("size", 0)
        cfg = [c.get("config_name") for c in cd.get("configs", [])][:25]
        print(f"== {i} | license {cd.get('license')} | gated {m.get('gated')} | {len(files)} files {tot/1e9:.2f} GB")
        print("   top:", ", ".join(f"{k} {v/1e9:.2f}GB" for k, v in by.most_common(12)))
        if cfg: print("   configs:", cfg)
    except Exception as e:
        print(f"== {i} ERR {e}")
