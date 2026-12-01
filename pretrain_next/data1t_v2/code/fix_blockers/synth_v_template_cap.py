#!/usr/bin/env python3
"""synth_v_template_cap.py - per-template token caps for the synth_v chunk (fix_blockers 2026-12-01, task 4). READ-ONLY on reels.
synth_v docs are chat-format (EOT USER ... ASSIST ... END). Template key = first 6 words of the user turn with digits -> '#'.
Readiness audit: two "read the log, find the record" templates hold 83% of synth_v tokens (token-weighted rep-4gram 0.61).
Selection (deterministic, seed 20261201):
  * docs longer than --s1-max-tok tokens are not s1 material -> listed as kind=too_long_for_s1 (kept for an s2/s3 long-context pool),
  * then each template keeps a random subset of its remaining docs up to --cap x (synth_v tokens after the length cut),
  * everything else is kept.
Writes <out>/synth_v_cap/TEMPLATES.json (share before/after per template) and DROP_cap.jsonl (lines for compact_reels_chunk.py --extra).
  synth_v_template_cap.py [--chunk synth_v_c000] [--cap 0.05] [--s1-max-tok 4096]
"""
import argparse, collections, glob, json, os, re, time
os.environ.setdefault("RAYON_NUM_THREADS", "4")
import numpy as np
from tokenizers import Tokenizer
R = "/opt/fd1t/reels_s1"; USER = 4
ap = argparse.ArgumentParser(); ap.add_argument("--chunk", default="synth_v_c000"); ap.add_argument("--cap", type=float, default=0.05)
ap.add_argument("--s1-max-tok", type=int, default=4096); ap.add_argument("--out", default="/opt/fd1t/fix_blockers/synth_v_cap")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); D = re.compile(r"\d+")
docs = []   # (part, start, len, key)
for p in sorted(glob.glob(f"{R}/{a.chunk}/part-*.u16")):
    pn = os.path.basename(p)[:-4]; x = np.memmap(p, np.uint16, "r"); e = np.flatnonzero(x == 0); b = np.r_[e, len(x)]
    heads = [x[s + 1:min(s + 40, t)].tolist() for s, t in zip(b[:-1], b[1:])]
    txt = tk.decode_batch(heads, skip_special_tokens=True)
    for s, t, h in zip(b[:-1].tolist(), b[1:].tolist(), txt):
        k = " ".join(D.sub("#", h.strip()).split()[:6]); docs.append((pn, s, t - s, k))
    print(time.strftime("%H:%M:%S"), pn, len(docs), flush=True)
tot = sum(d[2] for d in docs); by = collections.defaultdict(list)
for i, d in enumerate(docs): by[d[3]].append(i)
long_ = [i for i, d in enumerate(docs) if d[2] > a.s1_max_tok]; L = set(long_)
rest_tok = tot - sum(docs[i][2] for i in long_); cap_tok = a.cap * rest_tok
rng = np.random.default_rng(20261201); drop = {i: "too_long_for_s1" for i in long_}; rep = {}
for k, ids in by.items():
    ids2 = [i for i in ids if i not in L]; t_all = sum(docs[i][2] for i in ids); t2 = sum(docs[i][2] for i in ids2); keep_t = t2
    if t2 > cap_tok:
        order = rng.permutation(len(ids2)); keep_t = 0
        for j in order:
            i = ids2[j]
            if keep_t + docs[i][2] <= cap_tok: keep_t += docs[i][2]
            else: drop[i] = "template_cap"
    rep[k] = dict(docs=len(ids), tok_share_before=round(t_all / tot, 4), tok_kept_B=round(keep_t / 1e9, 4))
kept = tot - sum(docs[i][2] for i in drop)
for k in rep: rep[k]["tok_share_after"] = round(rep[k]["tok_kept_B"] * 1e9 / max(1, kept), 4)
top = dict(sorted(rep.items(), key=lambda t: -t[1]["tok_share_before"])[:40])
json.dump(dict(chunk=a.chunk, cap=a.cap, s1_max_tok=a.s1_max_tok, docs=len(docs), tokens_B=round(tot / 1e9, 3), kept_tokens_B=round(kept / 1e9, 3),
               dropped=collections.Counter(drop.values()), templates=len(rep), top_templates=top, created_utc=time.strftime("%FT%TZ", time.gmtime())),
          open(f"{a.out}/TEMPLATES.json", "w"), indent=1, ensure_ascii=False)
with open(f"{a.out}/DROP_cap.jsonl", "w") as w:
    for i, why in sorted(drop.items()):
        pn, s, l, k = docs[i]; w.write(json.dumps(dict(chunk=a.chunk, part=pn, start=s, len=l, kind=why, template=k), ensure_ascii=False) + "\n")
print("CAP_DONE", json.dumps(dict(tokens_B=round(tot / 1e9, 3), kept_B=round(kept / 1e9, 3), dropped=dict(collections.Counter(drop.values())))))
