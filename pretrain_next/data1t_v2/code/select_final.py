#!/usr/bin/env python3
"""select_final.py - scored/ -> final/<stage>/<group>/<source>/ using code/stage_plan.json; text is stored ONCE per stage pool,
repetition is expressed as epochs in the stage manifest (the loader repeats; nothing is duplicated on disk).

stage_plan.json: {"stages": {"s1": {"seq_len": 4096, "budget_B": 850, "sources": {"<src>": {"qs_min": 6.5, "epochs": 1.0, "max_B": null,
                    "extra": {"min_chars": 0, "drop_docs_lang": true}}}}, ...}}
A document may appear in several stage pools (e.g. the best maths in s1 and s3); the manifest counts unique tokens across stages once.
Long-document pools (s2/s3): extra.min_tokens_est filters docs by bytes/bpt >= N (for 16K/32K).
  select_final.py run [--procs 32]  ->  final/<stage>/..., final/STAGE_MANIFEST.json (per stage x source: docs, bytes, est tokens, epochs, consumed)
"""
import argparse, glob, io, json, os, sys, time, collections, multiprocessing as mp
R = "/opt/fd1t"; BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95, chat=4.2, synth=3.8)  # tok17 measured 2026-11-30 (bpt_tok17.py; en_web pending)


def shard(a):
    path, stage, rule = a
    g, s = path.split("/")[-3:-1]; out = f"{R}/final/{stage}/{g}/{s}/{os.path.basename(path)}"
    if os.path.exists(out + ".fin"): return stage, g, s, json.load(open(out + ".fin"))
    import zstandard as zstd
    os.makedirs(os.path.dirname(out), exist_ok=True); ex = rule.get("extra", {}); st = collections.Counter()
    fh = open(out + ".tmp", "wb"); zw = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh)
    for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8"):
        rec = json.loads(l); qf = rec.get("qf", {}); st["in"] += 1
        if qf.get("qs", 0) < rule.get("qs_min", 0): continue
        if ex.get("drop_docs_lang") and qf.get("docs_lang") and qf.get("qs", 0) < ex.get("docs_lang_qs_min", 99): continue
        b = len(rec["text"].encode())
        if b / BPT.get(g, 4.2) < ex.get("min_tokens_est", 0): continue
        if len(rec["text"]) < ex.get("min_chars", 0): continue
        zw.write(l.encode() if l.endswith("\n") else (l + "\n").encode()); st["docs"] += 1; st["bytes"] += b
    zw.close(); fh.close(); os.replace(out + ".tmp", out); json.dump(st, open(out + ".fin", "w"))
    return stage, g, s, st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=32); a = ap.parse_args()
    plan = json.load(open(f"{R}/code/stage_plan.json")); jobs = []
    for stg, sp in plan["stages"].items():
        for s, rule in sp["sources"].items():
            for p in sorted(glob.glob(f"{R}/scored/*/{s}/part-*.jsonl.zst")):
                if os.path.exists(p + ".sdone"): jobs.append((p, stg, rule))
    agg = collections.defaultdict(collections.Counter)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, (stg, g, s, st) in enumerate(pool.imap_unordered(shard, jobs)):
            agg[(stg, g, s)].update(st)
            if i % 50 == 0: print(time.strftime("%H:%M:%S"), i + 1, len(jobs), flush=True)
    man = dict(note="unique = selected text of the pool; consumed = unique x epochs (loader repeats); tokens are bytes/bpt estimates until tok17 shards exist",
               stages={})
    for (stg, g, s), st in sorted(agg.items()):
        rule = plan["stages"][stg]["sources"][s]; ut = st["bytes"] / BPT.get(g, 4.2) / 1e9
        if rule.get("max_B"): ut = min(ut, rule["max_B"])
        e = man["stages"].setdefault(stg, dict(seq_len=plan["stages"][stg]["seq_len"], budget_B=plan["stages"][stg]["budget_B"], sources={}, consumed_B=0))
        e["sources"][s] = dict(group=g, docs=st["docs"], bytes=st["bytes"], unique_B_est=round(ut, 3), epochs=rule["epochs"],
                               consumed_B_est=round(ut * rule["epochs"], 3), qs_min=rule.get("qs_min"))
        e["consumed_B"] = round(e["consumed_B"] + ut * rule["epochs"], 3)
    json.dump(man, open(f"{R}/final/STAGE_MANIFEST.json", "w"), indent=1)
    for stg, e in man["stages"].items(): print(stg, "consumed_B_est", e["consumed_B"], "budget", e["budget_B"])


if __name__ == "__main__":
    main()
