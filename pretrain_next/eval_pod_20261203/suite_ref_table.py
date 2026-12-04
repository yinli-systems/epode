#!/usr/bin/env python3
"""suite_ref_table.py (eval pod; 2026-12-04): reference numbers for suite_bpb.py, read from the existing score_valsuite.py results in
/opt/pretrain_next/evalsci/valsuite/{paloma_val_v1,main_v2}_scores/<model>.json, with the same headline rules
(Paloma: equal-weight mean over the 16 manifest slices; main_v2: mean over groups of the mean of the group's slice BPBs)."""
import glob, json, os
V = "/opt/pretrain_next/evalsci/valsuite"
for suite in ("paloma_val_v1", "main_v2"):
    man = json.load(open(f"{V}/{suite}/manifest.json")); sl = list(man["slices"])
    for f in sorted(glob.glob(f"{V}/{suite}_scores/*.json")):
        if f.endswith((".main.json", ".summary.json")): continue
        r = json.load(open(f)); m = r.get("metrics", r)
        get = lambda k: (m[k]["value"] if isinstance(m[k], dict) else m[k])
        try: b = {s: get(f"vs_bpb_{s}") for s in sl}
        except KeyError: continue
        if man.get("groups"):
            g = {k: sum(b[s] for s in ss) / len(ss) for k, ss in man["groups"].items()}; h = sum(g.values()) / len(g)
            extra = " ".join(f"{k}={v:.4f}" for k, v in g.items())
        else:
            h = sum(b.values()) / len(b); extra = ""
        print(f"REF {suite} {os.path.basename(f)[:-5]} {h:.4f} {extra}")
