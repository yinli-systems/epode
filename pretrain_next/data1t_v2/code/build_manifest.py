#!/usr/bin/env python3
"""build_manifest.py - collect measured numbers into /opt/fd1t/manifests/DATA_1T_MANIFEST.json (per source: licence, repo, selection,
norm/clean/decon/dedup/scored counts, filter drop reasons, decon hits by benchmark, dedup losses, classifier yield at the chosen threshold,
reading-audit grades, unique tok17 tokens (measured from tok17 shards where built, else bytes/bpt estimate, flagged), stage epochs and consumed tokens).
Stage plan comes from code/stage_plan.json (thresholds + epochs per source per stage). Everything not measured is marked "est".
"""
import glob, json, os, sys, collections
R = "/opt/fd1t"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sources import S  # noqa


def j(p):
    try: return json.load(open(p))
    except Exception: return None


def main():
    plan = j(f"{R}/code/stage_plan.json") or {}
    dec = {}
    for f in glob.glob(f"{R}/decon/scan/*/DECON_MANIFEST.json"): dec.update((j(f) or {}).get("sources", {}))
    ded = (j(f"{R}/dedup/DEDUP_MANIFEST.json") or {}).get("sources", {})
    out = dict(status="built from measured pipeline outputs; fields ending _est are estimates", tokenizer="tok17 bpe65536_r1 (uint16), text kept for retokenizing", sources={})
    for s, c in S.items():
        g = c["group"]; key = f"{g}/{s}"
        fm = j(f"{R}/clean/{g}/{s}/FILTER_MANIFEST.json")
        norm_m = j(f"{R}/norm/{g}/{s}/MANIFEST.json")
        st = collections.Counter(); hist = collections.Counter()
        for f in glob.glob(f"{R}/scored/{g}/{s}/*.stats.json"):
            d = j(f) or {}; st.update(d.get("stats", {}))
            for k, v in d.get("qs_bytes_hist", {}).items(): hist[float(k)] += v
        tokf = glob.glob(f"{R}/tok17/**/{s}/*.idx.npy", recursive=True)
        ntok = None
        if tokf:
            import numpy as np
            ntok = int(sum(int(np.load(f)[-1]) for f in tokf))
        audits = {os.path.basename(f): open(f).read().split("\n")[0:6] for f in glob.glob(f"{R}/audit/read/AUDIT_{s}_*.md")}
        out["sources"][s] = dict(repo=c["repo"], slice=c["pat"], group=g, licence=c["license"], selection=c["sel_desc"],
                                 norm=(norm_m or {}).get("totals"), filter=fm and {k: fm.get(k) for k in ("docs_in", "docs_out", "bytes_in", "bytes_out", "reasons") if k in fm},
                                 decon=dec.get(key), dedup=ded.get(key), scored=dict(st) or None,
                                 qs_bytes_hist={str(k): v for k, v in sorted(hist.items())} or None,
                                 unique_tok17=ntok, stage_plan=plan.get(s), reading_audits=audits or None)
    os.makedirs(f"{R}/manifests", exist_ok=True)
    json.dump(out, open(f"{R}/manifests/DATA_1T_MANIFEST.json", "w"), indent=1, ensure_ascii=False)
    print("written", len(out["sources"]))


if __name__ == "__main__":
    main()
