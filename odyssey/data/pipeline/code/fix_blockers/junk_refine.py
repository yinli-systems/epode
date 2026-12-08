#!/usr/bin/env python3
"""junk_refine.py --chunk X - confirm the broad junk CANDIDATES of decon_v2_scan_reels.py with strict rules (fix_blockers 2026-12-01, task 4).
READ-ONLY on reels. Input <dv2>/<chunk>/part-*.junkcand.jsonl; output <dv2>/<chunk>/JUNK_CONFIRMED.jsonl (part/start/len/kind/evidence; the
--extra format of compact_reels_chunk.py) and JUNK_REFINE.json (counts + 5 examples per kind for the log).kinds (2026-12-01):
  hosting_spam : the "Data compression is the reduction of the number of bits ..." web-hosting template (exact phrase).
  betting_seo  : >= 2 betting-brand hits (allpanel777, laser book 247, 99exch, reddy anna, lotus365, cricbet99, diamond exch, 11xplay, world777),
                 or 1 hit inside the first 400 characters (SEO prefix) - a single mention deep inside an otherwise normal page is kept.
  bible_ipsum  : >= 4 distinct "Bible ipsum" filler words (moveth, creepeth, replenish, firmament, yielding, dominion, abundantly), no "God",
                 and the filler covers >= 1 per 60 words (real Genesis text and essays quoting it are kept).
  unit_conv    : programme-generated converter pages: the TITLE (first non-empty line) is a "<number> <unit> to/in <unit>" /
                 "Convert(ing) <number> ..." / "<unit> to <unit> (conversion|converter)" pattern AND the body states a numeric conversion.
                 Textbook exercises, forum questions and explanations that merely contain "convert" are kept.
Not removed (reported only): kangxi radicals (encoding damage; fix = NFKC in future builds), chat pair mismatch (no reliable rule)."""
import argparse, collections, glob, json, os, re
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import numpy as np
from tokenizers import Tokenizer
R = os.environ.get("FD1T_REELS_ROOT", "/opt/fd1t/reels_s1")
BET = re.compile(r"(allpanel ?777|laser ?book ?247|\b99 ?exch\b|reddy ?anna (book|club|online|id)|\blotus ?365\b|cricbet ?99|diamondexch|\b11xplay\b|\bworld ?777\b|betbhai ?9|tiger ?exch)", re.I)
BIB = re.compile(r"\b(moveth|creepeth|replenish|firmament|yielding|dominion|abundantly)\b", re.I)
U = r"[A-Za-z][A-Za-z .²³/-]{0,28}"
TITLE = re.compile(rf"^(#+ *)?((how (to|do you) )?convert(ing|ion( of)?)? )?(about )?[0-9][0-9.,/ ]*\s?{U}\s(to|in|into|=)\s{U}(\s(conversion|converter|calculator))?\??\s*$"
                   rf"|^(#+ *)?{U}\s(to|into)\s{U}\s(conversion|converter|calculator)(\s.*)?$", re.I)
BODY = re.compile(r"[0-9][0-9.,]*\s?[A-Za-z]+ (is|are|equals?|=|is equal to|is equivalent to) [0-9][0-9.,]*", re.I)


def judge(kind, t):
    if kind == "hosting_spam":
        return "Data compression is the reduction of the number of bits" in t, "phrase"
    if kind == "betting_seo":
        m = BET.findall(t); first = BET.search(t[:400])
        return (len(m) >= 2 or first is not None), f"hits={len(m)} first400={bool(first)} {m[:3]}"
    if kind == "bible_ipsum":
        w = BIB.findall(t); nw = max(1, len(t.split()))
        return (len({x.lower() for x in w}) >= 4 and "God" not in t and len(w) * 60 >= nw), f"filler={len(w)} words={nw}"
    if kind == "unit_conv":
        title = next((l.strip() for l in t.split("\n") if l.strip()), "")[:160]
        return bool(TITLE.match(title) and BODY.search(t[:3000])), title
    return False, ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True); ap.add_argument("--dv2", default="/opt/fd1t/fix_blockers/decon_v2"); a = ap.parse_args()
    tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); d = f"{a.dv2}/{a.chunk}"
    cands = [json.loads(l) for f in sorted(glob.glob(f"{d}/part-*.junkcand.jsonl")) for l in open(f) if l.strip()]
    by = collections.defaultdict(list)
    for c in cands: by[c["part"]].append(c)
    stat = collections.Counter(); ex = collections.defaultdict(list); kept_ex = collections.defaultdict(list); out = []
    for pn, lst in by.items():
        x = np.memmap(f"{R}/{a.chunk}/{pn}.u16", np.uint16, "r")
        for i in range(0, len(lst), 256):
            b = lst[i:i + 256]; txt = tk.decode_batch([x[c["start"]:c["start"] + c["len"]].tolist() for c in b], skip_special_tokens=True)
            for c, t in zip(b, txt):
                stat[c["kind"] + "_cand"] += 1
                if c["kind"] not in ("hosting_spam", "betting_seo", "bible_ipsum", "unit_conv"): continue
                ok, ev = judge(c["kind"], t)
                if ok:
                    stat[c["kind"]] += 1; stat[c["kind"] + "_tokens"] += c["len"]
                    out.append(dict(chunk=a.chunk, part=pn, start=c["start"], len=c["len"], kind=c["kind"], evidence=ev[:160]))
                    if len(ex[c["kind"]]) < 5: ex[c["kind"]].append(t[:300])
                elif len(kept_ex[c["kind"]]) < 3: kept_ex[c["kind"]].append(t[:200])
    seen = set(); uniq = []
    for o in out:
        k = (o["part"], o["start"])
        if k not in seen: seen.add(k); uniq.append(o)
    with open(f"{d}/JUNK_CONFIRMED.jsonl.tmp", "w") as w:
        for o in uniq: w.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.replace(f"{d}/JUNK_CONFIRMED.jsonl.tmp", f"{d}/JUNK_CONFIRMED.jsonl")
    json.dump(dict(chunk=a.chunk, stats=stat, confirmed_docs=len(uniq), examples=ex, rejected_examples=kept_ex), open(f"{d}/JUNK_REFINE.json", "w"), indent=1, ensure_ascii=False)
    print("JUNK_REFINE", a.chunk, json.dumps(stat))


if __name__ == "__main__":
    main()
