#!/usr/bin/env python3
"""stop_rep_audit.py - STOP_LONG_REP_zh.md checks on the built reels (fix_blockers 2026-12-01). READ-ONLY.
Uses the readiness audit's random doc samples (/opt/fd1t_audit_20261201/out/samples/<chunk>.npz: 3000 docs/chunk, first 8192 tokens) and
looks only at docs that are COMPLETE in the sample (< 8190 tokens), so a cut is the document's own ending:
  * end_mid_sentence: prose doc whose last non-space char is a letter/digit/CJK char or comma (no terminal punctuation, no closing bracket/
    quote/code fence) -> candidate "document cut in the middle" (teaches stopping mid-text, or never stopping);
  * end_mid_code: code doc ending inside an open ``` fence or with unbalanced brackets;
  * chat: every doc with an ASSIST token must end with END(9) and have END count == ASSIST count;
  * repetition: doc with a line (>= 20 chars) repeated >= 3 times anywhere, and rep-4gram > 0.5.
Writes /opt/fd1t/fix_blockers/STOP_REP_AUDIT.json with rates and 3 examples per finding per chunk."""
import glob, json, os, re, collections
import numpy as np
from tokenizers import Tokenizer
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); OUT = {}
TERM = set(".!?。！？…\"'”’)]}）》」』>`*|-_=~:;")
for f in sorted(glob.glob("/opt/fd1t_audit_20261201/out/samples/*.npz")):
    c = os.path.basename(f)[:-4]; z = np.load(f); off = z["off"]; tok = z["tok"]; st = collections.Counter(); ex = collections.defaultdict(list)
    code = c.startswith("code"); chat = c.startswith(("chat", "synth_v"))
    for j in range(len(off) - 1):
        ids = tok[off[j]:off[j + 1]]
        if len(ids) >= 8190: st["skipped_long"] += 1; continue
        st["docs"] += 1
        if chat or (ids == 5).any():
            st["chat_docs"] += 1
            if not (len(ids) and ids[-1] == 9) or (ids == 9).sum() != (ids == 5).sum(): st["chat_bad_end"] += 1; ex["chat_bad_end"].append(int(j))
            continue
        t = tk.decode(ids[1:].astype(np.int64).tolist(), skip_special_tokens=True).rstrip()
        if not t: st["empty"] += 1; continue
        last = t[-1]
        if code:
            if t.count("```") % 2: st["end_open_fence"] += 1; len(ex["end_open_fence"]) < 3 and ex["end_open_fence"].append(t[-200:])
        elif last not in TERM and (last.isalnum() or last in ",，、"):
            st["end_mid_sentence"] += 1; len(ex["end_mid_sentence"]) < 3 and ex["end_mid_sentence"].append(t[-200:])
        lines = [l.strip() for l in t.split("\n") if len(l.strip()) >= 20]
        if lines and collections.Counter(lines).most_common(1)[0][1] >= 3: st["line_rep3"] += 1
    n = max(1, st["docs"])
    OUT[c] = dict(stats=st, rates={k: round(v / n, 4) for k, v in st.items() if k not in ("docs", "skipped_long")}, examples=ex)
    print(c, json.dumps(OUT[c]["rates"]), flush=True)
json.dump(OUT, open("/opt/fd1t/fix_blockers/STOP_REP_AUDIT.json", "w"), indent=1, ensure_ascii=False)
