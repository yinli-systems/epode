#!/usr/bin/env python3
"""sample_s1_mix.py MIX_FILE OUT_DIR TRAIN_TOK VAL_TOK (FLAGSHIP pod, nice 19 + ionice idle, read-only on the reels; 2026-12-06 04:00 Dubai,
). A small token sample of the live s1 mix for the SYNTH proxy A/B on the eval pod:
per chunk of --mix (weight w), 32 random contiguous slices totalling w*TRAIN_TOK tokens -> train_base.u16, and 4 other slices totalling
w*VAL_TOK -> val/<group>.u16 (held out: a val slice never overlaps a train slice). CARD.json lists every slice."""
import json, os, random, sys, glob
import numpy as np
mix = dict(x.split("=") for x in open(sys.argv[1]).read().strip().split(","))
O = sys.argv[2]; TT = int(sys.argv[3]); VT = int(sys.argv[4]); os.makedirs(f"{O}/val", exist_ok=True); R = "/opt/fd1t/reels_s1"
rnd = random.Random(1206); W = sum(float(v) for v in mix.values()); card = []; val = {}
with open(f"{O}/train_base.u16", "wb") as ft:
    for ch, w in mix.items():
        w = float(w) / W; parts = sorted(glob.glob(f"{R}/{ch}/part-*.u16"))
        if not parts: print("NO PARTS", ch, flush=True); continue
        grp = json.load(open(f"{R}/{ch}/CHUNK.json")).get("group", ch.rsplit("_c", 1)[0]); used = []
        for kind, tot, k in (("train", TT, 32), ("val", VT, 4)):
            n = max(2048, int(w * tot / k))
            for _ in range(k):
                for _try in range(50):
                    p = rnd.choice(parts); size = os.path.getsize(p) // 2
                    if size <= n: continue
                    off = rnd.randrange(0, size - n)
                    if all(not (q == p and abs(o - off) < n + l) for q, o, l in used): break
                used.append((p, off, n)); a = np.memmap(p, dtype=np.uint16, mode="r", offset=off * 2, shape=(n,))
                if kind == "train": ft.write(np.asarray(a).tobytes())
                else: val.setdefault(grp, []).append(np.asarray(a).copy())
                card.append(dict(kind=kind, chunk=ch, group=grp, part=os.path.basename(p), off=off, n=n))
for g, xs in val.items(): np.concatenate(xs).tofile(f"{O}/val/{g}.u16")
json.dump(dict(mix_weights=len(mix), train_tokens=os.path.getsize(f"{O}/train_base.u16") // 2,
               val_tokens={g: int(sum(len(x) for x in xs)) for g, xs in val.items()}, slices=card), open(f"{O}/CARD.json", "w"), indent=0)
print("S1_SAMPLE_DONE", os.path.getsize(f"{O}/train_base.u16") // 2, {g: int(sum(len(x) for x in xs)) for g, xs in val.items()}, flush=True)
