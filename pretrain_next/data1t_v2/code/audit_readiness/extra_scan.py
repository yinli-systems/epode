#!/usr/bin/env python3
"""extra_scan.py - follow-up checks on the reel samples (audit 2026-12-01; READ-ONLY; writes <audit>/out/EXTRA_SCAN.json), prompted by the BPB tails:
 * encoding damage: docs containing Kangxi / CJK-radical code points (U+2E80-U+2FDF, PDF-extraction artefact: '⼝' instead of '口'),
   U+FFFD, or UTF-8-read-as-Latin-1 mojibake (Ã© / â€™ / Â).
 * templating: share of sample tokens covered by the 10 most common 40-character doc prefixes (synthetic templates, SEO farms).
 * code chunk: share of docs with a ``` fence, starting with a markdown heading, or that look like a raw source file (no fence, >=30% of
   non-blank lines end with ; { } ) : or start with def/class/import/#include/public).
 * known junk templates seen in the tails: 'Data compression is the reduction' hosting spam, WordPress 'Bible ipsum' filler, unit-conversion
   calculator pages ('conversion factor' / 'To convert'), betting-site SEO prefixes ('allpanel777', 'laser book', '99 exch')."""
import glob, json, os, re, collections
import numpy as np
from tokenizers import Tokenizer
AUD = "/opt/fd1t_audit_20261201"; tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
KX = re.compile("[⺀-⿟]"); MOJ = re.compile("Ã[\u0080-¿]|â€|Â[ -¿]")
JUNK = dict(hosting_spam=re.compile(r"Data compression is the reduction of the number of bits"), bible_ipsum=re.compile(r"(moveth|yielding|replenish)\b.*\b(moveth|yielding|replenish|dominion)\b", re.S),
            unit_conv=re.compile(r"(conversion factor|To convert [0-9.,]+ \w+ (to|into) )"), betting_seo=re.compile(r"(allpanel777|laser ?book ?247|99 ?exch|reddy anna|lotus ?365|cricbet99)", re.I))
CODEL = re.compile(r"(;|\{|\}|\)|:)\s*$"); CODES = re.compile(r"^\s*(def |class |import |from \S+ import|#include|public |private |function |package |using )")
out = {}
for f in sorted(glob.glob(f"{AUD}/out/samples/*.npz")):
    name = os.path.basename(f)[:-4]; z = np.load(f); off, tok = z["off"], z["tok"]; n = len(off) - 1
    c = collections.Counter(); pref = collections.Counter(); ntok = 0
    for j in range(n):
        ids = tok[off[j] + 1:off[j + 1]].astype(np.int64); t = tk.decode(ids.tolist(), skip_special_tokens=False); ntok += len(ids)
        if KX.search(t): c["kangxi_radicals"] += 1
        if "�" in t: c["replacement_char"] += 1
        if MOJ.search(t): c["mojibake"] += 1
        for k, rx in JUNK.items():
            if rx.search(t[:4000]): c[k] += 1
        pref[re.sub(r"\d", "0", t[:40])] += len(ids)
        if name.startswith("code"):
            lines = [l for l in t.split("\n") if l.strip()]
            if "```" in t: c["code_fence"] += 1
            if lines and lines[0].lstrip().startswith("#") and not lines[0].lstrip().startswith(("#include", "#!", "#define")): c["md_heading_first"] += 1
            if "```" not in t and lines and (sum(bool(CODEL.search(l)) for l in lines) >= 0.3 * len(lines) or CODES.match(lines[0])): c["raw_source_like"] += 1
    out[name] = dict(n=n, **{k: round(v / n, 4) for k, v in sorted(c.items())},
                     top10_prefix_token_share=round(sum(v for _, v in pref.most_common(10)) / max(ntok, 1), 4),
                     top3_prefixes=[(p, round(v / max(ntok, 1), 4)) for p, v in pref.most_common(3)])
    print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
json.dump(out, open(f"{AUD}/out/EXTRA_SCAN.json", "w"), indent=1, ensure_ascii=False)
