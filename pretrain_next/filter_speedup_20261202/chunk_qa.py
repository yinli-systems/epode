#!/usr/bin/env python3
"""chunk_qa.py - content-quality gate for packed reels chunks.

For each chunk: 400 documents drawn at random positions from its parts, decoded with the training tokenizer, then measured:
  rep4      share of docs whose word-4-gram (zh: char-8-gram) repetition ratio > 0.30   (repetitive text teaches looping)
  line_rep  share of docs where a line of >= 30 chars occurs >= 3 times                 (templated / scraped boilerplate)
  short     share of docs under 64 tokens
  boiler    share of docs with cookie / subscribe / click-here / casino / ... phrases
  fffd      share of docs with U+FFFD replacement characters                            (broken encoding)
  lang      share of docs in the wrong script for the chunk's language (zh chunk: CJK < 20% of letters; en chunk: CJK > 20%)
  neardup   share of sampled docs that have a near-duplicate (MinHash Jaccard >= 0.8 on word 5-gram shingles) in the same sample
  chat_end  (chat-type chunks) share of conversations whose last assistant turn does not end with END (id 9)
A chunk FAILS when any metric is above its limit (LIMITS, per chunk type); the report says which. Results: fix_blockers/qa/<chunk>.json,
plus fix_blockers/qa/<chunk>.pass when it passes. usage: chunk_qa.py [CHUNK ...]   (default: every chunk in reels_s1 without a qa file)
"""
import glob, json, os, random, re, sys, hashlib
import numpy as np
from tokenizers import Tokenizer
R = "/opt/fd1t"; OUTD = f"{R}/fix_blockers/qa"; os.makedirs(OUTD, exist_ok=True)
T = Tokenizer.from_file(f"{R}/tok/bpe65536_r1.json")
EOT, END = 0, 9
BOILER = re.compile(r"(?i)cookie policy|accept (all )?cookies|subscribe to our|sign up for (our|the) newsletter|click here|all rights reserved|"
                    r"add to cart|free shipping|casino|betting odds|viagra|privacy policy|terms of service|版权所有|点击这里|免责声明|扫码关注|下载app")
CJK = re.compile(r"[一-鿿]")
LIMITS = {  # chunk type -> metric limits (share of sampled docs)
    "web":  dict(rep4=.03, line_rep=.06, short=.10, boiler=.08, fffd=.01, lang=.05, neardup=.01),
    "zh":   dict(rep4=.03, line_rep=.06, short=.10, boiler=.08, fffd=.01, lang=.05, neardup=.01),
    "code": dict(rep4=.15, line_rep=.30, short=.20, boiler=.10, fffd=.01, lang=1.0, neardup=.02),
    "math": dict(rep4=.06, line_rep=.10, short=.10, boiler=.08, fffd=.01, lang=.10, neardup=.01),
    "ref":  dict(rep4=.03, line_rep=.08, short=.10, boiler=.08, fffd=.01, lang=.05, neardup=.01),
    "bench": dict(rep4=.05, line_rep=.08, short=1.0, boiler=.05, fffd=.01, lang=.05, neardup=.02),
    "paper": dict(rep4=.03, line_rep=.08, short=.10, boiler=.08, fffd=.05, lang=.05, neardup=.01),
    "chat": dict(rep4=.05, line_rep=.08, short=.30, boiler=.05, fffd=.01, lang=1.0, neardup=.02, chat_end=.01),
    "synth": dict(rep4=.30, line_rep=.15, short=.40, boiler=.05, fffd=.01, lang=1.0, neardup=.05, chat_end=.02),
}


def ctype(c):
    d = re.sub(r"_c\d+$", "", c)
    if d in ("nemohq", "dclm", "fwedu4", "web_misc", "web_syn"): return "web"
    if d in ("zh", "zh_ref", "zh_syn"): return "zh"
    if d.startswith("code"): return "code"
    if d.startswith("math") or d == "synth_misc": return "math"
    if d == "bench_train": return "bench"
    if d == "sci": return "paper"
    if d in ("wiki", "ref_long", "se", "fwedu5"): return "ref"
    if d == "chat": return "chat"
    return "synth"   # fmt_follow, ifcons, concise_reason, synth_v*


def rep_ratio(t, zh):
    if zh:
        s = re.sub(r"\s", "", t); g = [s[i:i + 8] for i in range(0, max(0, len(s) - 7))]
    else:
        w = t.split(); g = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    return 0.0 if len(g) < 20 else 1 - len(set(g)) / len(g)


def minhash(t, k=64):
    w = t.lower().split(); sh = {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))} or {t[:50]}
    hs = np.array([int.from_bytes(hashlib.blake2b(x.encode("utf-8", "replace"), digest_size=8).digest(), "little") for x in sh], dtype=np.uint64)
    rng = np.random.default_rng(7); a = rng.integers(1, 2 ** 61, k, dtype=np.uint64); b = rng.integers(0, 2 ** 61, k, dtype=np.uint64)
    return ((hs[None, :] * a[:, None] + b[:, None]) % np.uint64((1 << 61) - 1)).min(1)


def sample_docs(c, n=400):
    parts = sorted(glob.glob(f"{R}/reels_s1/{c}/part-*.u16")); docs = []; rnd = random.Random(hash(c) & 0xffff)
    if not parts: return docs
    tries = 0; seen = set()
    while len(docs) < n and tries < n * 6:
        tries += 1; pf = rnd.choice(parts); a = np.memmap(pf, dtype=np.uint16, mode="r")
        if len(a) < 1000: continue
        s = rnd.randrange(0, max(1, len(a) - 300000)); w = np.asarray(a[s:s + 300000]); z = np.flatnonzero(w == EOT)
        if len(z) >= 2 and (pf, s + int(z[0])) not in seen:          # the same document is never sampled twice
            seen.add((pf, s + int(z[0]))); docs.append(w[z[0] + 1:z[1]])
    return docs


def qa(c):
    ty = ctype(c); lim = LIMITS[ty]; docs = sample_docs(c)
    if not docs: return dict(chunk=c, type=ty, error="no docs sampled")
    txt = [T.decode(d.tolist(), skip_special_tokens=False)[:20000] for d in docs]; n = len(txt); zh = ty == "zh"
    m = dict(
        rep4=sum(rep_ratio(t, zh) > .30 for t in txt) / n,
        line_rep=sum(any(v >= 3 for v in __import__("collections").Counter(l.strip() for l in t.split("\n") if len(l.strip()) >= 30).values()) for t in txt) / n,
        short=sum(len(d) < 64 for d in docs) / n,
        boiler=sum(bool(BOILER.search(t)) for t in txt) / n,
        fffd=sum("�" in t for t in txt) / n,
        lang=(sum(len(CJK.findall(t)) < .2 * max(1, sum(ch.isalpha() for ch in t)) for t in txt) / n if zh
              else sum(len(CJK.findall(t)) > .2 * max(1, sum(ch.isalpha() for ch in t)) for t in txt) / n))
    sig = np.stack([minhash(t) for t in txt]); dup = 0
    for i in range(n):
        j = (sig[i + 1:] == sig[i]).mean(1) if i + 1 < n else np.zeros(0)
        if (j >= .8).any(): dup += 1
    m["neardup"] = dup / n
    if "chat_end" in lim:
        m["chat_end"] = sum(int(d[-1]) != END for d in docs if (d == 5).any()) / max(1, sum((d == 5).any() for d in docs))
    m = {k: round(float(v), 4) for k, v in m.items()}
    fails = {k: v for k, v in m.items() if v > lim.get(k, 1.0)}
    r = dict(chunk=c, type=ty, n=n, median_tokens=int(np.median([len(d) for d in docs])), metrics=m, limits=lim, fails=fails, passed=not fails,
             worst_examples={k: [t[:300] for t in txt if (k == "rep4" and rep_ratio(t, zh) > .3) or (k == "boiler" and BOILER.search(t))][:3] for k in fails})
    json.dump(r, open(f"{OUTD}/{c}.json", "w"), ensure_ascii=False, indent=1)
    if r["passed"]: open(f"{OUTD}/{c}.pass", "w").write("ok\n")
    elif os.path.exists(f"{OUTD}/{c}.pass"): os.rename(f"{OUTD}/{c}.pass", f"{OUTD}/{c}.pass.revoked")
    return r


if __name__ == "__main__":
    cs = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{R}/reels_s1/*_c*/CHUNK.json")
                                if not os.path.exists(f"{OUTD}/{os.path.basename(os.path.dirname(f))}.json"))
    for c in cs:
        r = qa(c)
        print(f"{'PASS' if r.get('passed') else 'FAIL'} {c:20s} {r.get('type','?'):5s} med={r.get('median_tokens')} {json.dumps(r.get('metrics', r.get('error')))} "
              f"{('FAILS ' + json.dumps(r['fails'])) if r.get('fails') else ''}", flush=True)
