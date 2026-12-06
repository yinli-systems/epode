#!/usr/bin/env python3
"""stage_chunk.py (FLAGSHIP pod; 2026-12-06 16:05 Dubai). — batch 1 of the new data enters at the
step-16000 restart. Packs already-cleaned documents into a STAGING reels chunk (/opt/fd1t/staging/<chunk>), same layout as build_reels.py /
rcqa_full_build.py: [EOT] + tokens per doc, docs in a fixed hashed order, part-NNNN.u16 of <= 1 Gtok, CHUNK.json in the same schema.
The chunk then goes through the official gates (decon_v2 scan, junk refine, compaction, heldout keys, chunk_qa) before any --mix use.

Usage: stage_chunk.py CHUNK GROUP DOMAIN GATE_NOTE  IN1 [IN2 ...]      (IN = .jsonl or .jsonl.zst with a "text" field; "src" optional)
Per doc: literal control/role strings removed; docs whose token ids hit the special range (< 32) dropped; exact-duplicate texts dropped;
docs < 40 chars dropped. Lessons A1/A2/E7: nothing in these docs may carry chat/END/role tokens."""
import collections, hashlib, io, json, os, re, sys, time
import numpy as np, zstandard
from tokenizers import Tokenizer
CH, GROUP, DOM, NOTE = sys.argv[1:5]; INS = sys.argv[5:]; O = f"/opt/fd1t/staging/{CH}"; os.makedirs(O, exist_ok=True)
EOT, PARTTOK = 0, 1_000_000_000; T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); t0 = time.time()
CTRL = re.compile(r"<\|[a-z_/]+\|>")
c = collections.Counter(); by_src = collections.Counter(); docs = []; seen = set()
def lines(p):
    if p.endswith(".zst"):
        with open(p, "rb") as fh: yield from io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
    else: yield from open(p, encoding="utf-8")
texts = []
for p in INS:
    for l in lines(p):
        try: j = json.loads(l)
        except Exception: c["bad_json"] += 1; continue
        t = CTRL.sub("", j.get("text") or "").strip(); c["read"] += 1
        if len(t) < 40: c["short"] += 1; continue
        h = hashlib.md5(t.encode()).hexdigest()
        if h in seen: c["exact_dup"] += 1; continue
        seen.add(h); texts.append((t, j.get("src") or os.path.basename(os.path.dirname(p)) or DOM, h))
B = 2000; enc = []
for i in range(0, len(texts), B):
    for (t, s, h), e in zip(texts[i:i + B], T.encode_batch([x[0] for x in texts[i:i + B]], add_special_tokens=False)):
        if not e.ids or min(e.ids) < 32: c["special_id"] += 1; continue
        a = np.array([EOT] + e.ids, dtype=np.uint16); enc.append((int(hashlib.sha256(f"{CH}|{h}".encode()).hexdigest()[:12], 16), a, s))
enc.sort(key=lambda x: x[0])
part, cur, curtok, ntok, parts = 0, [], 0, 0, []
def flush():
    global part, cur, curtok
    if not cur: return
    a = np.concatenate(cur); fn = f"{O}/part-{part:04d}.u16"; a.tofile(fn + ".tmp"); os.replace(fn + ".tmp", fn)
    parts.append((fn, int(len(a)))); part += 1; cur = []; curtok = 0
for _, a, s in enc:
    cur.append(a); curtok += len(a); ntok += len(a); by_src[s] += len(a)
    if curtok >= PARTTOK: flush()
flush()
card = {"group": GROUP, "chunk": CH, "parts": len(parts),
        "stats": {"docs": int(c["read"]), "kept": len(enc), "dup": int(c["exact_dup"]), "low": 0, "rule": int(c["short"] + c["special_id"]), "val": 0,
                  "reject": 0, "para_dup": 0, "para_chars_removed": 0, "tokens": int(ntok)},
        "tokens_by_source": dict(by_src),
        "cuts": {s: {"group": GROUP, "domain": DOM, "top": None, "gate": NOTE} for s in by_src},
        "filter_counts": dict(c), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builder": "data_hunt_20261206/stage_chunk.py",
        "inputs": INS}
json.dump(card, open(f"{O}/CHUNK.json", "w"), indent=1, ensure_ascii=False)
print("STAGE_CHUNK_DONE", CH, len(enc), "docs", ntok, "tokens", dict(by_src), dict(c), round(time.time() - t0), "s", flush=True)
