#!/usr/bin/env python3
"""decon_v2_scan_reels.py - exact per-document decontamination list for built reels chunks under the CURRENT (v2) 13-gram index.
fix_blockers 2026-12-01. READ-ONLY on reels; writes only under --out.

Why: most packed shards were decontaminated with the v1 index (104 sets); the 16 sets added 11-30 18:26 (agieval, global_mmlu, mmlu_cf,
mathqa, gsm1k, ...) never ran on them. This scans the TOKENS THE TRAINER WILL SEE (reels docs decoded back to text) with
/opt/fd1t/decon/master_index13.npz (v2 merge, 120 names) and pipeline/decontam.py's exact drop rule:
  13-gram word hashes of NFKC-lowercased text (decontam.grams, reproduced bit-exactly here, checked by --selfcheck);
  all-CJK 13-gram windows need the next gram to hit too; windows with >= N-2 short (<=2 char, non-CJK) words are ignored;
  drop if >= 1 benchmark-item gram hits, or >= 20 hits from held-out LM documents (vs_lm_*, vs_probes_eot_doc).
A 2^31-bit bitmap prefilter (gram >> 33) is applied before the exact searchsorted; it is a superset test, so results are identical.

Output per chunk: <out>/<chunk>/part-NNNN.decon.npz  (start = offset of the doc's leading EOT inside the part, length incl. EOT,
hits, strict, bench = first hit set id) for every doc that would be DROPPED, plus docs/tokens scanned; and <out>/<chunk>/DROP.jsonl
(one line per dropped doc: part, start, len, hits, sets, span) and <out>/<chunk>/SUMMARY.json.
Docs are EOT-led; chat docs contain role/END ids, which are skipped when decoding (the decontam scan saw the same text).
  decon_v2_scan_reels.py --chunk zh_c000 [--procs 4] [--parts 0,1] [--max-docs N]   |   --selfcheck
"""
import argparse, collections, glob, json, os, re, sys, time, unicodedata, multiprocessing as mp
os.environ.setdefault("RAYON_NUM_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
sys.path.insert(0, "/opt/fd1t/code/pipeline")
import decontam as DC
import xxhash

R = "/opt/fd1t/reels_s1"; IDX = "/opt/fd1t/decon/master_index13.npz"; TOK = "/opt/fd1t/tok/bpe65536_r1.json"
N = DC.N; POW = DC.POW; LM_MIN = DC.LM_MIN_HITS
G = BN = NAMES = BITS = None; STRICT_SET = None; T = None
# task 4 (same decode pass): broad junk CANDIDATES from the readiness-audit tails; refined later (junk_refine.py) before any list is final
JUNK = dict(hosting_spam=re.compile(r"Data compression is the reduction of the number of bits"),
            bible_ipsum=re.compile(r"\b(moveth|creepeth|replenish|firmament|yielding|dominion|abundantly)\b", re.I),
            betting_seo=re.compile(r"(allpanel ?777|laser ?book ?247|99 ?exch\b|reddy ?anna|lotus ?365|cricbet ?99|diamond ?exch|11xplay|world ?777)", re.I),
            unit_conv=re.compile(r"(conversion factor|To convert [0-9.,]+ [A-Za-z ]+ (to|into) |[0-9.,]+ [a-z]+ (to|in) [a-z]+ converter|Convert [0-9.,]+ [A-Za-z]+ to )"),
            kangxi=re.compile("[\u2f00-\u2fd5]"))
BIBLE = ("moveth", "creepeth", "replenish", "firmament", "yielding", "dominion", "abundantly")
BET = ("allpanel", "laser", "exch", "reddy", "lotus", "cricbet", "11xplay", "world 777", "world777")
KX_FIRST = re.compile("[\u2f00-\u2fd5]")


def load_index():
    global G, BN, NAMES, BITS, STRICT_SET
    z = np.load(IDX); G, BN, NAMES = z["grams"], z["bench"], z["names"]
    BITS = np.zeros(1 << 28, np.uint8)                      # 2^31 bits = 256 MB, shared read-only after fork
    k = (G >> np.uint64(33)).astype(np.int64); np.bitwise_or.at(BITS, k >> 3, (1 << (k & 7)).astype(np.uint8))
    STRICT_SET = np.array([not str(x).startswith(("vs_lm_", "vs_probes_eot_doc")) for x in NAMES], bool)


def tok():
    global T
    if T is None:
        from tokenizers import Tokenizer
        T = Tokenizer.from_file(TOK)
    return T


def grams(text, cache):
    """== decontam.grams (same words, same xxh64 word hash, same polynomial), with a faster cache path."""
    w = DC.WORD.findall(DC.AR_DIAC.sub("", unicodedata.normalize("NFKC", text).lower()))
    if len(w) < N: return None, w
    vals = list(map(cache.get, w))
    if None in vals:
        for i, v in enumerate(vals):
            if v is None:
                x = w[i]; v = xxhash.xxh64_intdigest(x.encode()); vals[i] = v
                if len(cache) < 3_000_000: cache[x] = v
    ids = np.array(vals, np.uint64)
    n = len(ids) - N + 1; out = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N): out += ids[j:j + n] * POW[j]
    return out, w


def doc_hits(text, cache):
    g, w = grams(text, cache)
    if g is None: return 0, 0, -1, None
    k = (g >> np.uint64(33)).astype(np.int64); cand = (BITS[k >> 3] >> (k & 7).astype(np.uint8)) & 1
    if not cand.any(): return 0, 0, -1, None
    ci = np.flatnonzero(cand); gc = g[ci]; pc = np.searchsorted(G, gc); pc[pc >= len(G)] = 0; mc = G[pc] == gc
    if not mc.any(): return 0, 0, -1, None
    m = np.zeros(len(g), bool); m[ci[mc]] = True; pos = np.zeros(len(g), np.int64); pos[ci] = pc
    cjk = np.fromiter((len(x) == 1 and "㐀" <= x <= "鿿" for x in w), bool, len(w)); cs = np.r_[0, np.cumsum(cjk)]
    win = (cs[N:] - cs[:-N]) == N; nxt = np.zeros(len(m), bool); nxt[:max(0, len(m) - N)] = m[N:]; m = m & (~win | nxt)
    short = np.fromiter((len(x) <= 2 and not ("㐀" <= x[:1] <= "鿿") for x in w), bool, len(w)); ss = np.r_[0, np.cumsum(short)]
    m = m & ((ss[N:] - ss[:-N]) < N - 2)
    h = int(m.sum())
    if h == 0: return 0, 0, -1, None
    b = BN[pos[m]]; strict = int(STRICT_SET[b].sum())
    if not (strict >= 1 or (h - strict) >= LM_MIN): return 0, 0, -1, None
    sets = collections.Counter(str(NAMES[x]) for x in b).most_common(4); i = int(np.flatnonzero(m)[0])
    return h, strict, int(b[0]), dict(sets=sets, span=" ".join(w[max(0, i - 4):i + N + 4])[:300])


def scan_part(args):
    chunk, path, out, max_docs = args
    pn = os.path.basename(path)[:-4]; dst = f"{out}/{chunk}/{pn}.decon.npz"
    if os.path.exists(dst) and not max_docs: return dst, None
    a = np.memmap(path, dtype=np.uint16, mode="r"); e = np.flatnonzero(a == 0); e = np.r_[e, len(a)]
    nd = len(e) - 1 if not max_docs else min(max_docs, len(e) - 1)
    cache = {}; S = []; L = []; H = []; ST = []; B = []; info = []; J = []; t0 = time.time(); B_SZ = 512
    for j0 in range(0, nd, B_SZ):
        j1 = min(nd, j0 + B_SZ)
        blk = a[e[j0]:e[j1]].tolist(); b0 = int(e[j0])
        seqs = [blk[int(e[j]) - b0:int(e[j + 1]) - b0] for j in range(j0, j1)]
        texts = tok().decode_batch(seqs, skip_special_tokens=True)
        for jj, t in enumerate(texts):
            tt = t[:20000]; tl = tt.lower(); kinds = []
            if "data compression is the reduction" in tl and JUNK["hosting_spam"].search(tt): kinds.append("hosting_spam")
            if sum(x in tl for x in BIBLE) >= 4 and "god" not in tl and len({x.lower() for x in JUNK["bible_ipsum"].findall(tt)}) >= 4: kinds.append("bible_ipsum")
            if any(x in tl for x in BET) and JUNK["betting_seo"].search(tt): kinds.append("betting_seo")
            if "conver" in tl and JUNK["unit_conv"].search(tt): kinds.append("unit_conv")
            if KX_FIRST.search(tt) and len(JUNK["kangxi"].findall(tt)) >= 3: kinds.append("kangxi")
            for k in kinds: J.append(dict(part=pn, start=int(e[j0 + jj]), len=int(e[j0 + jj + 1] - e[j0 + jj]), kind=k, head=t[:160]))
            h, st, b, inf = doc_hits(t, cache)
            if h:
                j = j0 + jj; S.append(int(e[j])); L.append(int(e[j + 1] - e[j])); H.append(h); ST.append(st); B.append(b); info.append(inf)
    toks = int(e[nd] - e[0]) if nd else 0
    res = dict(part=pn, docs=int(nd), tokens=toks, dropped=len(S), dropped_tokens=int(sum(L)), junk_cand=len(J), secs=round(time.time() - t0, 1))
    if not max_docs:
        os.makedirs(f"{out}/{chunk}", exist_ok=True)
        np.savez(dst + ".tmp.npz", start=np.array(S, np.int64), length=np.array(L, np.int64), hits=np.array(H, np.int32), strict=np.array(ST, np.int32),
                 bench=np.array(B, np.int32), docs=nd, tokens=toks)
        os.replace(dst + ".tmp.npz", dst)
        with open(f"{out}/{chunk}/{pn}.drop.jsonl.tmp", "w") as f:
            for s, l, h, st, inf in zip(S, L, H, ST, info): f.write(json.dumps(dict(part=pn, start=s, len=l, hits=h, strict=st, **inf), ensure_ascii=False) + "\n")
        os.replace(f"{out}/{chunk}/{pn}.drop.jsonl.tmp", f"{out}/{chunk}/{pn}.drop.jsonl")
        with open(f"{out}/{chunk}/{pn}.junkcand.jsonl.tmp", "w") as f:
            for x in J: f.write(json.dumps(x, ensure_ascii=False) + "\n")
        os.replace(f"{out}/{chunk}/{pn}.junkcand.jsonl.tmp", f"{out}/{chunk}/{pn}.junkcand.jsonl")
    return dst, res


def selfcheck():
    """grams() == decontam.grams on real reels text; prefilter never rejects a true hit."""
    load_index(); f = sorted(glob.glob(f"{R}/zh_c000/part-*.u16"))[0]; a = np.memmap(f, dtype=np.uint16, mode="r")
    e = np.flatnonzero(a[:20_000_000] == 0); c1 = {}; c2 = {}; n = 0
    for j in range(min(2000, len(e) - 1)):
        t = tok().decode(a[e[j]:e[j + 1]].astype(np.int64).tolist(), skip_special_tokens=True)
        g1, _ = grams(t, c1); g2, _ = DC.grams(t, c2)
        assert (g1 is None and len(g2) == 0) or np.array_equal(g1, g2); n += 1
    k = (G >> np.uint64(33)).astype(np.int64); assert ((BITS[k >> 3] >> (k & 7).astype(np.uint8)) & 1).all()
    print("SELFCHECK_OK docs", n, "index grams", len(G), "names", len(NAMES))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--chunk"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--parts", default="")
    ap.add_argument("--out", default="/opt/fd1t/fix_blockers/decon_v2"); ap.add_argument("--max-docs", type=int, default=0); ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--root", default=R, help="reels root (default reels_s1; e.g. /opt/fd1t/fix_blockers/reels_clean to re-scan a compacted copy)")
    a = ap.parse_args()
    if a.selfcheck: return selfcheck()
    load_index(); tok()
    parts = sorted(glob.glob(f"{a.root}/{a.chunk}/part-*.u16"))
    if a.parts: parts = [p for p in parts if int(os.path.basename(p)[5:9]) in {int(x) for x in a.parts.split(",")}]
    jobs = [(a.chunk, p, a.out, a.max_docs) for p in parts]; tot = collections.Counter(); t0 = time.time()
    print(time.strftime("%H:%M:%S"), "SCAN", a.chunk, "parts", len(parts), "index names", len(NAMES), flush=True)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for dst, res in pool.imap_unordered(scan_part, jobs):
            if res:
                for k in ("docs", "tokens", "dropped", "dropped_tokens"): tot[k] += res[k]
                print(time.strftime("%H:%M:%S"), json.dumps(res), f"{res['tokens'] / max(1e-9, res['secs']) / 1e6:.2f}Mtok/s", flush=True)
    if a.max_docs: return print("BENCH", a.chunk, json.dumps(tot), round(time.time() - t0, 1))
    # summary over all parts present (also parts scanned by earlier runs)
    sm = collections.Counter(); sets = collections.Counter(); n_parts = 0
    for f in sorted(glob.glob(f"{a.out}/{a.chunk}/part-*.decon.npz")):
        z = np.load(f); n_parts += 1; sm["docs"] += int(z["docs"]); sm["tokens"] += int(z["tokens"]); sm["dropped"] += len(z["start"]); sm["dropped_tokens"] += int(z["length"].sum())
        for b in z["bench"]: sets[str(NAMES[b])] += 1
    with open(f"{a.out}/{a.chunk}/DROP.jsonl", "w") as w:
        for f in sorted(glob.glob(f"{a.out}/{a.chunk}/part-*.drop.jsonl")): w.write(open(f).read())
    extra = set(json.load(open("/opt/fd1t/decon/master_index13.v2merge.meta.json"))["extra_sets"])
    summ = dict(chunk=a.chunk, index=IDX, index_names=int(len(NAMES)), parts_scanned=n_parts, parts_total=len(parts), **sm,
                drop_rate_docs=round(sm["dropped"] / max(1, sm["docs"]), 6), drop_rate_tokens=round(sm["dropped_tokens"] / max(1, sm["tokens"]), 6),
                first_set_counts=dict(sets.most_common()), first_set_in_v2_extra=sum(v for k, v in sets.items() if k in extra or k.removeprefix("x_") in extra), created_utc=time.strftime("%FT%TZ", time.gmtime()))
    json.dump(summ, open(f"{a.out}/{a.chunk}/SUMMARY.json", "w"), indent=1)
    print("SCAN_DONE", json.dumps({k: v for k, v in summ.items() if k != "first_set_counts"}), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
