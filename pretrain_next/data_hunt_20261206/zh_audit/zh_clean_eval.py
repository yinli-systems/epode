"""zh_clean_eval.py (flagship): apply zh_clean_v3 to 20k docs per zh source; rates + 25 dropped examples per reason + 15 repaired diffs."""
import os, sys, io, json, glob, random, collections, zstandard
sys.path.insert(0, "/opt/tmp"); from zh_clean_v3 import repair, verdict, strip_contacts
OUT = "/opt/tmp/zh_clean_eval"; os.makedirs(OUT, exist_ok=True); stats = {}
for sdir in sorted(glob.glob("/opt/fd1t/clean/zh/*")):
    src = os.path.basename(sdir); fs = sorted(glob.glob(f"{sdir}/*.jsonl.zst")); random.Random("ce" + src).shuffle(fs)
    n = 0; c = collections.Counter(); ex = collections.defaultdict(list); rep = []; ch_in = ch_out = 0
    for f in fs[:40]:
        with open(f, "rb") as fh:
            rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for i, l in enumerate(rd):
                if i >= 500: break
                try: t = json.loads(l).get("text", "")
                except Exception: continue
                n += 1; t2 = repair(t); t2, kc = strip_contacts(t2); c["contact_lines"] += kc > 0; ch_in += len(t); ch_out += len(t2)
                if t2 != t: c["repaired"] += 1; len(rep) < 15 and rep.append((t[:300], t2[:300]))
                k, why = verdict(t2, src)
                if not k: c[why] += 1; len(ex[why]) < 25 and ex[why].append(t2[:500])
        if n >= 20000: break
    stats[src] = dict(n=n, chars_kept=round(ch_out / max(1, ch_in), 4), **{k: round(100 * v / max(1, n), 2) for k, v in c.items()}); print(src, stats[src], flush=True)
    with open(f"{OUT}/drops_{src}.txt", "w") as f:
        for why, L in ex.items():
            for t in L: f.write(f"##### {why}\n{t}\n\n")
        for a, b in rep: f.write(f"##### REPAIR\n--- {a}\n+++ {b}\n\n")
json.dump(stats, open(f"{OUT}/stats.json", "w"), ensure_ascii=False, indent=1); print("ZH_CLEAN_EVAL_DONE", flush=True)
