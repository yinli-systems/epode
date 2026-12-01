#!/usr/bin/env python3
"""volume_ledger_collect.py - READ-ONLY metadata walk (fix_blockers 2026-12-01, task 3): per accepted source, bytes and shard counts at each
pipeline stage on the new pod, plus the measured yields needed to turn them into unique-token estimates. Writes one JSON (argv[1]).
Stages: raw/<s> (downloaded, not normalised), norm/<g>/<s> (normalised, waiting for filter), stage4/<g>/<s> (filter input staging),
clean/<g>/<s> (filtered; .fdone; not yet decon), decon/text/<g>/<s> (.cdone; split into used-by-reels vs unused), reels tokens by source.
Yields: dedup_g/<G>/DEDUP_MANIFEST.json kept/docs per source; reels CHUNK.json stats per chunk; decon manifests dropped/docs."""
import glob, json, os, sys, collections
R = "/opt/fd1t"; cuts = {k: v for k, v in json.load(open(f"{R}/code/accepted_cuts.json")).items() if not k.startswith("_")}


def walk(d, suffix=None, marker=None):
    n = b = 0
    if not os.path.isdir(d): return dict(n=0, gb=0.0)
    for root, _, fs in os.walk(d):
        for f in fs:
            if suffix and not f.endswith(suffix): continue
            if marker and not os.path.exists(os.path.join(root, f) + marker): continue
            try: b += os.path.getsize(os.path.join(root, f)); n += 1
            except OSError: pass
    return dict(n=n, gb=round(b / 2**30, 3))


used = set()
for f in glob.glob(f"{R}/reels_s1/_used/*.txt"):
    used |= {l.strip() for l in open(f) if l.strip()}
out = dict(sources={}, dedup={}, chunks={}, decon_manifest={})
for s, c in cuts.items():
    g = c["group"]; o = dict(group=g, domain=c.get("domain"), top=c.get("top"))
    o["raw"] = walk(f"{R}/raw/{s}"); o["norm"] = walk(f"{R}/norm/{g}/{s}", ".jsonl.zst"); o["stage4"] = walk(f"{R}/stage4/{g}/{s}", ".jsonl.zst")
    o["clean_fdone"] = walk(f"{R}/clean/{g}/{s}", ".jsonl.zst", ".fdone"); o["clean_all"] = walk(f"{R}/clean/{g}/{s}", ".jsonl.zst")
    dd = f"{R}/decon/text/{g}/{s}"; un = dict(n=0, gb=0.0); us = dict(n=0, gb=0.0); cd_only = 0
    if os.path.isdir(dd):
        for f in os.listdir(dd):
            if f.endswith(".cdone"):
                p = os.path.join(dd, f[:-6])
                if not os.path.exists(p): cd_only += 1; continue
                t = us if p in used else un; t["n"] += 1; t["gb"] = round(t["gb"] + os.path.getsize(p) / 2**30, 3)
    o["decon_unused"] = un; o["decon_used_present"] = us; o["decon_cdone_only"] = cd_only
    out["sources"][s] = o
for m in glob.glob(f"{R}/dedup_g/*/DEDUP_MANIFEST.json"):
    out["dedup"][m.split("/")[-2]] = json.load(open(m))
for cj in glob.glob(f"{R}/reels_s1/*/CHUNK.json"):
    c = json.load(open(cj)); out["chunks"][c["chunk"]] = dict(group=c["group"], stats=c["stats"], tokens_by_source=c.get("tokens_by_source"))
for m in glob.glob(f"{R}/decon/scan/*/DECON_MANIFEST.json"):
    out["decon_manifest"][m.split("/")[-2]] = {k: dict(docs=v["docs"], dropped=v["dropped"]) for k, v in json.load(open(m))["sources"].items()}
q = [l.split() for l in open(f"{R}/code/ingest_queue.txt") if l.strip()]; out["ingest_queue"] = q
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("OK", len(out["sources"]))
