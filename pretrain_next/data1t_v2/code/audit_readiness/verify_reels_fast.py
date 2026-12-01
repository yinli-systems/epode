#!/usr/bin/env python3
"""verify_reels_fast.py ROOT [--chunks a,b,...] [--out JSON] [--sample-docs 3000] [--heldout]
READ-ONLY, numpy-vectorised version of data1t_v2/code/verify_reels.py (same checks, same semantics), audit 2026-12-01.
Checks (identical meaning to verify_reels.py):
 (1) shard reuse across ROOT/_used/*.txt; exact-duplicate documents across chunks (owner = first chunk in sorted order, as the old script)
 (2) per part: first token is EOT; EOT count per chunk == CHUNK.json stats.kept; END(9) only in docs that contain a USER(4)/ASSIST(5) token
 (4) every _used shard lives under decon/text/<group>/<source>/, has .cdone, and <source> is in accepted_cuts.json
 (5) tokens per STAGES group vs the s1 targets
Extra (new): within-chunk exact duplicates, doc-length distribution (frac <50 tok, >=8K/16K/32K docs and token shares), other special ids,
chat format checks (END count == ASSIST count, chat doc ends with END), days of training per chunk/group under MIX_s1 at 17.7B tok/day,
held-out exact-overlap check (--heldout: tokenise ROOT/heldout/*.jsonl and look the docs up among all reel docs), and a reproducible random
sample of documents per chunk (first 8192 tokens) saved to <outdir>/samples/<chunk>.npz for the BPB / repetition probe.
Doc hash = two independent 64-bit polynomial hashes (mod 2^64, odd bases) over random per-token values + length (exact-match semantics like blake2b of the tokens).
Writes only to --out / its directory; never writes inside ROOT."""
import sys, os, glob, json, collections, argparse, time
import numpy as np

EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9
SH = dict(s1=dict(en_web=0.33, zh=0.22, code=0.17, math=0.15, ref=0.10, synth=0.01, chat=0.005, charlevel=0.005))
DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", se="en_web", wiki="ref", sci="ref", ref_long="ref", bench_train="ref",
             zh="zh", zh_ref="zh", code="code", code_syn="code", math_web="math", math_syn="math", synth_misc="synth", synth_verified="synth",
             synth_v="synth", chat="chat", ifcons="charlevel")
CAP = dict(en_web=1.5, zh=1.5, code=2.5, math=2.5, ref=3.0, synth=2.0, chat=4.0, charlevel=4.0)   # make_mix.py epoch caps
TPD = 17.7e9
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--chunks", default=""); ap.add_argument("--out", default="/opt/fd1t_audit_20261201/out/VERIFY_FAST.json")
ap.add_argument("--sample-docs", type=int, default=3000); ap.add_argument("--sample-maxtok", type=int, default=8192)
ap.add_argument("--heldout", action="store_true"); ap.add_argument("--cuts", default="/opt/fd1t/code/accepted_cuts.json")
ap.add_argument("--block", type=int, default=96_000_000)
A = ap.parse_args(); R = A.root.rstrip("/"); OUTD = os.path.dirname(A.out); os.makedirs(f"{OUTD}/samples", exist_ok=True)
assert not os.path.abspath(OUTD).startswith(os.path.abspath(R)), "never write inside ROOT"
rng = np.random.default_rng(20261201)
T1 = rng.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
T2 = rng.integers(1, 2**63, size=65536, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
P1, P2 = 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F
_TB = {}


def table(k, n):
    """k in ('p1','p2','i1','i2'): powers P^j / P^-j mod 2^64 for j < n (cached, grown on demand)."""
    t = _TB.get(k)
    if t is None or len(t) < n:
        base = {"p1": P1, "p2": P2, "i1": pow(P1, -1, 2**64), "i2": pow(P2, -1, 2**64)}[k]
        m = max(n, 2 * (len(t) if t is not None else 0), 1 << 20); x = np.full(m, base, np.uint64); x[0] = 1
        with np.errstate(over="ignore"): t = np.cumprod(x, dtype=np.uint64)
        _TB[k] = t
    return t


def hash_docs(x, starts):
    """x: a block of tokens that starts with EOT; starts: positions (in x) of the EOT that leads each doc. Doc i = x[starts[i]+1 : starts[i+1]].
    h = sum_j T[x_k] * P^(k - starts_i - 1) over k in [starts_i, starts_{i+1}) (the leading EOT adds the constant T[0]*P^-1), computed as
    reduceat(T[x] * P^k) * P^-(starts_i + 1): exact per-doc polynomial hash with no per-token position arithmetic."""
    n = len(x)
    if len(starts) == 0: return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    with np.errstate(over="ignore"):
        h1 = np.add.reduceat(T1[x] * table("p1", n + 1)[:n], starts) * table("i1", n + 1)[starts + 1]
        h2 = np.add.reduceat(T2[x] * table("p2", n + 1)[:n], starts) * table("i2", n + 1)[starts + 1]
    return h1, h2


rep = dict(tool="verify_reels_fast.py", root=R, started_utc=time.strftime("%FT%TZ", time.gmtime()), problems=[], chunks={})
# (1) shard reuse  (4) accepted + decon'd inputs
seen = collections.defaultdict(list)
for f in sorted(glob.glob(f"{R}/_used/*.txt")):
    for l in open(f):
        p = l.strip()
        if p: seen[p].append(os.path.basename(f))
dups = {p: v for p, v in seen.items() if len(v) > 1}
if dups: rep["problems"].append(dict(kind="shard_used_twice", n=len(dups), examples=list(dups.items())[:5]))
cuts = json.load(open(A.cuts))
bad4 = [p for p in seen if not (("/decon/text/" in p) and os.path.exists(p + ".cdone") and p.split("/")[-2] in cuts)]
if bad4: rep["problems"].append(dict(kind="non_accepted_or_non_decon_input", n=len(bad4), examples=bad4[:5]))
rep["shards"] = dict(n_used=len(seen), used_twice=len(dups), not_accepted_or_not_decon=len(bad4),
                     zst_still_local=sum(os.path.exists(p) for p in seen), per_used_file={os.path.basename(f): sum(1 for l in open(f) if l.strip()) for f in glob.glob(f"{R}/_used/*.txt")})
try:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
except Exception:
    tk = None
want = set(A.chunks.split(",")) if A.chunks else None
H1s, H2s, Ls, CIs = [], [], [], []; names = []; groups = collections.Counter(); lens_by_chunk = {}
for cj in sorted(glob.glob(f"{R}/*/CHUNK.json")):
    c = json.load(open(cj)); d = os.path.dirname(cj); name = c["chunk"]; dom = c["group"]
    if want and name not in want: continue
    t0 = time.time(); ci = len(names); names.append(name)
    kept = c["stats"].get("kept"); nsamp = min(A.sample_docs, kept or 0)
    pick = np.sort(np.random.default_rng(sum(map(ord, name)) * 7919 + 1).choice(kept, nsamp, replace=False)) if nsamp else np.zeros(0, np.int64)
    samp_tok, samp_off, samp_idx, samp_len = [], [0], [], []
    eot = 0; ntok = 0; starts_ok = True; endbad = 0; cnt_special = collections.Counter(); chat_end_ne_assist = 0; chat_not_end_with_end = 0
    lens_all = []; empty_docs = 0; dbase = 0; part_n = 0
    for part in sorted(glob.glob(f"{d}/part-*.u16")):
        a = np.memmap(part, np.uint16, "r"); n = len(a); ntok += n; part_n += 1
        if n == 0: continue
        if a[0] != EOT: starts_ok = False
        e = np.flatnonzero(a == EOT); eot += len(e)
        if len(e) == 0: continue
        bnd = np.r_[e, n]; lens = (np.diff(bnd) - 1).astype(np.int64); lens_all.append(lens.astype(np.int32)); empty_docs += int((lens == 0).sum())
        # blocks of whole docs
        i0 = 0
        while i0 < len(e):
            s0 = e[i0]; i1 = int(np.searchsorted(e, s0 + A.block, side="left")); i1 = max(i1, i0 + 1)
            t = bnd[i1]; x = np.asarray(a[s0:t])
            st = e[i0:i1] - s0; ln = lens[i0:i1]
            h1, h2 = hash_docs(x, st); H1s.append(h1); H2s.append(h2); Ls.append(ln.astype(np.int64)); CIs.append(np.full(len(st), ci, np.int16))
            sp = np.flatnonzero(x < 32); spv = x[sp].astype(np.int64); nonE = spv != EOT
            if nonE.any():
                did = np.searchsorted(st, sp[nonE], side="right") - 1; v = spv[nonE]
                for k, m in zip(*np.unique(v, return_counts=True)): cnt_special[int(k)] += int(m)
                nd = len(st)
                ce = np.bincount(did[v == END], minlength=nd); cu = np.bincount(did[v == USER], minlength=nd); ca = np.bincount(did[v == ASSIST], minlength=nd)
                endbad += int(((ce > 0) & (cu == 0) & (ca == 0)).sum())
                if dom == "chat":
                    chat_end_ne_assist += int((ce != ca).sum())
                    lastt = x[np.minimum(st + ln, len(x) - 1)].astype(np.int64); chat_not_end_with_end += int(((ln > 0) & (lastt != END)).sum())
            elif dom == "chat":
                chat_end_ne_assist += 0; chat_not_end_with_end += int((ln > 0).sum())
            # samples: global doc index dbase + i
            lo, hi = np.searchsorted(pick, [dbase + i0, dbase + i1])
            for gi in pick[lo:hi]:
                li = int(gi - dbase - i0); s = int(st[li]); L = int(ln[li]); tk_ = x[s:s + 1 + min(L, A.sample_maxtok)].astype(np.uint16)
                samp_tok.append(tk_); samp_off.append(samp_off[-1] + len(tk_)); samp_idx.append(int(gi)); samp_len.append(L)
            i0 = i1
        dbase += len(e)
    L = np.concatenate(lens_all) if lens_all else np.zeros(0, np.int32); lens_by_chunk[name] = L
    if samp_tok:
        np.savez(f"{OUTD}/samples/{name}.npz", tok=np.concatenate(samp_tok), off=np.asarray(samp_off, np.int64), idx=np.asarray(samp_idx, np.int64), doclen=np.asarray(samp_len, np.int64))
    tl = L.astype(np.int64).sum() or 1
    dl = dict(n_docs=int(len(L)), mean=round(float(L.mean()), 1) if len(L) else 0, p50=int(np.percentile(L, 50)) if len(L) else 0,
              p90=int(np.percentile(L, 90)) if len(L) else 0, p99=int(np.percentile(L, 99)) if len(L) else 0, max=int(L.max()) if len(L) else 0,
              frac_lt50=round(float((L < 50).mean()), 4) if len(L) else 0, empty=empty_docs,
              docs_ge8k=int((L >= 8192).sum()), docs_ge16k=int((L >= 16384).sum()), docs_ge32k=int((L >= 32768).sum()),
              tok_share_ge8k=round(float(L[L >= 8192].astype(np.int64).sum() / tl), 4), tok_ge8k_B=round(float(L[L >= 8192].astype(np.int64).sum() / 1e9), 3),
              tok_ge16k_B=round(float(L[L >= 16384].astype(np.int64).sum() / 1e9), 3), tok_ge32k_B=round(float(L[L >= 32768].astype(np.int64).sum() / 1e9), 3))
    ok = (eot == kept) and starts_ok and endbad == 0 and ntok == c["stats"].get("tokens", ntok)
    rep["chunks"][name] = dict(domain=dom, group=DOM2G.get(dom, dom), parts=part_n, tokens=int(ntok), tokens_chunkjson=c["stats"].get("tokens"), eot=int(eot), kept=kept,
                               starts_with_eot=starts_ok, end_outside_chat=int(endbad), special_ids={str(k): v for k, v in sorted(cnt_special.items())},
                               chat_end_ne_assist=chat_end_ne_assist if dom == "chat" else None, chat_not_ending_with_end=chat_not_end_with_end if dom == "chat" else None,
                               ok=bool(ok), doclen=dl, stats=c["stats"], tokens_by_source=c.get("tokens_by_source"), built_utc=c.get("built_utc"),
                               samples_saved=len(samp_idx), seconds=round(time.time() - t0, 1))
    if not ok: rep["problems"].append(dict(kind="chunk_integrity", chunk=name, eot=int(eot), kept=kept, starts_with_eot=starts_ok, end_outside_chat=int(endbad), tokens=int(ntok)))
    if tk is not None and samp_tok:
        rep["chunks"][name]["decoded_samples"] = [tk.decode(t[1:80].tolist(), skip_special_tokens=False)[:200] for t in samp_tok[:3]]
    groups[DOM2G.get(dom, dom)] += ntok
    print(time.strftime("%H:%M:%S"), name, json.dumps({k: rep["chunks"][name][k] for k in ("tokens", "eot", "kept", "ok", "end_outside_chat", "seconds")}), flush=True)
# (1b) duplicates (exact token sequences) across / within chunks
H1 = np.concatenate(H1s); H2 = np.concatenate(H2s); LL = np.concatenate(Ls); CI = np.concatenate(CIs); del H1s, H2s, Ls, CIs
g = np.arange(len(H1)); o = np.lexsort((g, LL, H2, H1)); h1, h2, ll, ci = H1[o], H2[o], LL[o], CI[o]
first = np.ones(len(o), bool); first[1:] = (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1]) | (ll[1:] != ll[:-1])
own = ci[np.maximum.accumulate(np.where(first, np.arange(len(o)), 0))]
dupm = ~first; cross = dupm & (own != ci); within = dupm & (own == ci)
cp = collections.Counter(); wp = collections.Counter()
for a_, b_ in zip(own[cross], ci[cross]): cp[(names[a_], names[b_])] += 1
for a_ in ci[within]: wp[names[a_]] += 1
if cp: rep["problems"].append(dict(kind="duplicate_docs_across_chunks", n=int(cross.sum()), pairs={f"{a}|{b}": n for (a, b), n in cp.most_common(20)}))
rep["duplicates"] = dict(cross_chunk_docs=int(cross.sum()), cross_pairs={f"{a}|{b}": n for (a, b), n in cp.most_common(30)},
                         within_chunk_docs=int(within.sum()), within_by_chunk=dict(wp.most_common()),
                         within_tokens=int(ll[within].sum()), cross_tokens=int(ll[cross].sum()))
for nm in names: rep["chunks"][nm]["within_chunk_exact_dup_docs"] = int(wp.get(nm, 0))
# held-out exact overlap
if A.heldout and tk is not None:
    ho = {}; keyset = (h1, h2, ll)
    for f in sorted(glob.glob(f"{R}/heldout/*.jsonl")):
        gname = os.path.basename(f)[:-6]; texts = [json.loads(l) for l in open(f) if l.strip()]
        texts = [t if isinstance(t, str) else (t.get("text") or "") for t in texts]
        if not texts: ho[gname] = dict(n=0); continue
        ids = [[EOT] + e_.ids for e_ in tk.encode_batch(texts, add_special_tokens=False)]
        x = np.concatenate([np.asarray(i, np.uint16) for i in ids]); ln = np.asarray([len(i) - 1 for i in ids], np.int64); st = np.r_[0, np.cumsum(ln + 1)[:-1]].astype(np.int64)
        a1, a2 = hash_docs(x, st)
        j = np.searchsorted(h1, a1); j = np.minimum(j, len(h1) - 1); hit = 0
        for q in range(len(a1)):
            k = j[q]
            while k < len(h1) and h1[k] == a1[q]:
                if h2[k] == a2[q] and ll[k] == ln[q]: hit += 1; break
                k += 1
        ho[gname] = dict(n_docs=len(texts), tokens=int(ln.sum()), exact_in_reels=int(hit), short_lt50=int((ln < 50).sum()))
    rep["heldout"] = ho
    if any(v.get("exact_in_reels") for v in ho.values()): rep["problems"].append(dict(kind="heldout_doc_in_reels", per_group={k: v.get("exact_in_reels") for k, v in ho.items()}))
# (5) mixture + days of training under MIX_s1
tot = sum(groups.values()) or 1; sh = SH["s1"]
rep["mixture"] = {gname: dict(tokens_B=round(v / 1e9, 3), share_built=round(v / tot, 4), target=sh.get(gname)) for gname, v in groups.items()}
mixf = f"{R}/MIX_s1.txt"
if os.path.exists(mixf):
    mix = {k: float(v) for k, v in (x.split("=") for x in open(mixf).read().strip().split(",") if x)}
    days = {}; gw = collections.Counter()
    for nm, w in mix.items():
        t = rep["chunks"].get(nm, {}).get("tokens"); gw[DOM2G.get(nm.rsplit("_c", 1)[0], nm)] += w
        days[nm] = dict(weight=w, tokens_B=round(t / 1e9, 3) if t else None, tok_per_day_B=round(w * TPD / 1e9, 3), days_per_epoch=round(t / (w * TPD), 2) if t else None)
    gd = {}
    for gname, w in gw.items():
        t = groups.get(gname, 0); dpe = t / (w * TPD) if w else None
        gd[gname] = dict(mix_weight=round(w, 4), target=sh.get(gname), tokens_B=round(t / 1e9, 3), days_per_epoch=round(dpe, 2) if dpe else None,
                         epoch_cap=CAP.get(gname), days_until_cap=round(dpe * CAP.get(gname, 1.5), 2) if dpe else None)
    rep["mix_s1"] = dict(file_mtime_utc=time.strftime("%FT%TZ", time.gmtime(os.path.getmtime(mixf))), sum_w=round(sum(mix.values()), 6), per_chunk=days, per_group=gd,
                         chunks_not_in_mix=[n for n in names if n not in mix], mix_not_built=[n for n in mix if n not in rep["chunks"]])
rep["finished_utc"] = time.strftime("%FT%TZ", time.gmtime())
json.dump(rep, open(A.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(dict(problems=rep["problems"], mixture=rep["mixture"], duplicates={k: v for k, v in rep["duplicates"].items() if k != "within_by_chunk"},
                      heldout=rep.get("heldout"), mix_groups=rep.get("mix_s1", {}).get("per_group")), indent=1, ensure_ascii=False)[:8000])
