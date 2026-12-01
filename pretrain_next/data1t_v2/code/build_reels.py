#!/usr/bin/env python3
"""build_reels.py - accepted documents -> trainer reels (kf12_reels format), appendable in chunks.

Trainer format (pretrain_next/orig/kf12_reels.py, train_owner_generic.py --reels ROOT --mix d1=w1,d2=w2): ROOT/<domain>/<part>.u16 (uint16
tok17 ids), every document LED by EOT (id 0), documents never split across parts; rows are random seq+1 windows, the attention mask isolates
documents at EOT. Appending = writing a NEW domain directory (e.g. zh_c003) and re-launching/resuming the trainer with a --mix that includes it
(MixedReels.load_state keeps the positions of existing domains; a domain's row count is fixed when the trainer starts).

  build_reels.py --group zh --chunk zh_c000 --out /opt/fd1t/reels_s1 [--procs 16] [--max-shards N]
Selection per document (all must hold):
  * source listed in code/accepted_cuts.json for this group (only audited cuts); e5 >= the source threshold. Threshold = (1-top) quantile of
    the source's ORIGINAL e5 distribution (qs_norm for score-first sources; else qs_emb); e5 from the record ("e5") or qs_emb/<shard>.eqs.npy.
  * not dropped by global dedup (dedup_g/<group>/keep/<g>__<s>__<shard>.npz; if no mask exists the shard is SKIPPED, never used undeduped)
  * rules_v2 pass (after fix_text: CCI <n> -> \\n, QA tail junk stripped)
  * not in the held-out val set: md5(id) % 1000 == 7 -> ROOT/heldout/<group>.jsonl (texts as JSON strings, the trainer's KF_VAL_DIR format);
    since fix_blockers 2026-12-01 a held-out candidate with ANY long paragraph already in the para Bloom is dropped (stats val_para_seen)
Chat records (rec["messages"]): EOT <|user|>\\n... <|assistant|>\\n... END(9) per assistant turn. Plain text with a special id inside -> rejected.
A shard is used once per group (logs in ROOT/_used/<group>.txt) so later chunks only take new shards.
Output: ROOT/<chunk>/part-NNNN.u16 (~1 Gtok each) + ROOT/<chunk>/CHUNK.json (sources, docs, tokens, per-source token counts).
"""
import argparse, glob, hashlib, io, json, os, sys, time, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rules_v2 import rule_reason, fix_text
from text_clean import collapse_dups, scrub_pii, para_dedup, long_cot   # 2026-11-30: repeat repair, PII, paragraph dedup, no long CoT
R = "/opt/fd1t"; EOT, USER, ASSIST, SYSTEM, END = 0, 4, 5, 6, 9; ROLE = {"user": USER, "assistant": ASSIST, "system": SYSTEM}
T = None


def tok():
    global T
    if T is None:
        from tokenizers import Tokenizer
        T = Tokenizer.from_file(f"{R}/tok/bpe65536_r1.json")
    return T


def encode(rec):
    m = rec.get("messages") or (rec.get("meta") or {}).get("messages")
    if m:
        ids = [EOT]
        for x in m:
            r = ROLE.get(x.get("role"))
            if r is None: return None
            ids += [r] + tok().encode("\n" + (x.get("content") or "").strip(), add_special_tokens=False).ids
            if r == ASSIST: ids.append(END)
        return ids
    ids = tok().encode(rec["text"], add_special_tokens=False).ids
    if ids and min(ids) < 32: return None
    return [EOT] + ids


# speedup 2026-12-01 (main-approved), env FD_JUNK=1 (default off = old behaviour): dropjunk kinds at BUILD time with the
# fix_blockers code UNCHANGED - candidates exactly as decon_v2_scan_reels.scan_part (on the decoded document, first 20000 chars), confirmed by
# junk_refine.judge (hosting_spam, betting_seo, bible_ipsum, unit_conv; kangxi is report-only there and is not dropped here). The check runs
# after para_dedup, so the paragraph Bloom sees exactly what it saw before -> output == (FD_JUNK=0 build) + compact_reels_chunk(--extra
# JUNK_CONFIRMED). Cheap superset prefilter on the raw lower-cased text before decoding.
JUNK_ON = os.environ.get("FD_JUNK", "0") == "1"
_JK = None


def _junk_mods():
    global _JK
    if _JK is None:
        sys.path.insert(0, os.path.join(HERE, "fix_blockers"))
        import decon_v2_scan_reels as DV, junk_refine as JR
        _JK = (DV, JR)
    return _JK


_TRIG = ("data compression is the reduction", "conver", "moveth", "creepeth", "replenish", "firmament", "yielding", "dominion", "abundantly",
         "allpanel", "laser", "exch", "reddy", "lotus", "cricbet", "11xplay", "world 777", "world777")


def junk_drop(r, ids):
    m = r.get("messages") or ((r.get("meta") if isinstance(r.get("meta"), dict) else {}) or {}).get("messages")
    raw = ("\n".join((x.get("content") or "") for x in m) if m else r["text"]).lower()
    if not any(x in raw for x in _TRIG): return False
    DV, JR = _junk_mods(); J = DV.JUNK
    t = tok().decode(ids, skip_special_tokens=True); tt = t[:20000]; tl = tt.lower(); kinds = []
    if "data compression is the reduction" in tl and J["hosting_spam"].search(tt): kinds.append("hosting_spam")
    if sum(x in tl for x in DV.BIBLE) >= 4 and "god" not in tl and len({x.lower() for x in J["bible_ipsum"].findall(tt)}) >= 4: kinds.append("bible_ipsum")
    if any(x in tl for x in DV.BET) and J["betting_seo"].search(tt): kinds.append("betting_seo")
    if "conver" in tl and J["unit_conv"].search(tt): kinds.append("unit_conv")
    return any(JR.judge(k, t)[0] for k in kinds)


def threshold(g, s, top):
    fs = sorted(glob.glob(f"{R}/qs_norm/{g}__{s}__*.eqs.npy")) or sorted(glob.glob(f"{R}/qs_emb/{g}__{s}__*.eqs.npy"))
    if not fs: return None
    q = np.concatenate([np.load(f).astype(np.float32) for f in fs[:300]]); return float(np.quantile(q, 1 - top))


def shard_job(a):
    p, g, s, th = a
    b = os.path.basename(p); km = f"{R}/dedup_g/{g}/keep/{g}__{s}__{b}.npz"
    if not os.path.exists(km): return p, None, "no_dedup_mask"
    keep = np.load(km)["keep"]; qe = f"{R}/qs_emb/{g}__{s}__{b}.eqs.npy"; qv = np.load(qe).astype(np.float32) if os.path.exists(qe) else None
    if th is not None and qv is None:
        import zstandard as _z
        with open(p, "rb") as fh:
            first = io.TextIOWrapper(_z.ZstdDecompressor().stream_reader(fh), encoding="utf-8").readline()
        if "e5" not in json.loads(first): return p, None, "not_scored_yet"   # never select on a missing score; retried in a later chunk
    import zstandard as zstd
    toks = []; val = []; st = dict(docs=0, kept=0, dup=0, low=0, rule=0, val=0, reject=0, para_dup=0, para_chars_removed=0, tokens=0)
    for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")):
        st["docs"] += 1
        if not keep[i]: st["dup"] += 1; continue
        r = json.loads(l); e = r.get("e5", qv[i] if qv is not None and i < len(qv) else None)
        if th is not None and (e is None or e < th): st["low"] += 1; continue      # th None = proven source accepted at its native bucket (no e5 gate)
        r["text"] = scrub_pii(collapse_dups(fix_text(r["text"], s), g), g)
        if long_cot(r["text"], s): st["rule"] += 1; continue
        if rule_reason(r["text"], g, s, dict(lang=r.get("lang"), path=(r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("path"))): st["rule"] += 1; continue
        if int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 == 7:
            # fix_blockers 2026-12-01: a held-out doc must pass the same cross-document paragraph Bloom as training docs. Any long paragraph
            # already packed -> the doc is a (near-)twin of trained text: neither held out nor trained. Its paragraphs are added to the Bloom,
            # so later training twins of a held-out doc are stripped too (prose groups; others rely on dedup_group.sh --frozen-used).
            if not (r.get("messages") or (r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("messages")):
                _t2, _rm = para_dedup(r["text"], g)
                if _rm: st["val_para_seen"] = st.get("val_para_seen", 0) + 1; continue
            val.append(r["text"]); st["val"] += 1; continue
        if not (r.get("messages") or (r.get("meta") if isinstance(r.get("meta"), dict) else {}).get("messages")):
            t2, rm = para_dedup(r["text"], g)
            if rm * 2 > len(r["text"]): st["para_dup"] += 1; continue
            st["para_chars_removed"] += rm; r["text"] = t2
        ids = encode(r)
        if ids is None: st["reject"] += 1; continue
        if JUNK_ON and junk_drop(r, ids): st["junk"] = st.get("junk", 0) + 1; continue
        toks.append(np.asarray(ids, np.uint16)); st["kept"] += 1; st["tokens"] += len(ids)
    return p, (np.concatenate(toks) if toks else np.zeros(0, np.uint16), val), st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", default=""); ap.add_argument("--domain", default=""); ap.add_argument("--chunk", required=True)
    ap.add_argument("--out", default=f"{R}/reels_s1"); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--max-shards", type=int, default=0)
    a = ap.parse_args(); key = a.domain or a.group
    cuts = {s: c for s, c in json.load(open(f"{HERE}/accepted_cuts.json")).items() if not s.startswith("_") and (c.get("domain") == a.domain if a.domain else c["group"] == a.group)}
    g = key
    os.makedirs(f"{a.out}/_used", exist_ok=True); os.makedirs(f"{a.out}/heldout", exist_ok=True); usedf = f"{a.out}/_used/{g}.txt"
    used = set(open(usedf).read().split()) if os.path.exists(usedf) else set(); jobs = []
    for s, c in cuts.items():
        sg = c["group"]; th = threshold(sg, s, c["top"]) if c.get("top") else None        # "top": null -> native-bucket acceptance (gate passed without e5)
        if c.get("top") and th is None: continue
        for p in sorted(glob.glob(f"{R}/decon/text/{sg}/{s}/part-*.jsonl.zst")):
            if os.path.exists(p + ".cdone") and p not in used: jobs.append((p, sg, s, th))
    if a.max_shards: jobs = jobs[:a.max_shards]
    d = f"{a.out}/{a.chunk}"; os.makedirs(d, exist_ok=True); part = 0; buf = []; nbuf = 0; tot = dict(); persrc = {}
    def flush():
        nonlocal part, buf, nbuf
        if not buf: return
        np.concatenate(buf).tofile(f"{d}/part-{part:04d}.u16.tmp"); os.replace(f"{d}/part-{part:04d}.u16.tmp", f"{d}/part-{part:04d}.u16"); part += 1; buf = []; nbuf = 0
    vf = open(f"{a.out}/heldout/{g}.jsonl", "a")
    with mp.get_context("fork").Pool(a.procs) as pool, open(usedf, "a") as uf:
        for i, (p, res, st) in enumerate(pool.imap_unordered(shard_job, jobs)):
            if res is None: continue
            arr, val = res; buf.append(arr); nbuf += len(arr)
            for t in val: vf.write(json.dumps(t, ensure_ascii=False) + "\n")
            s = p.split("/")[-2]; persrc[s] = persrc.get(s, 0) + int(st["tokens"])
            for k, v in st.items(): tot[k] = tot.get(k, 0) + v
            uf.write(p + "\n")
            if nbuf >= (1 << 30): flush()
            if i % 50 == 0: print(time.strftime("%H:%M:%S"), i + 1, len(jobs), json.dumps(tot), flush=True)
    flush(); vf.close()
    json.dump(dict(group=g, chunk=a.chunk, parts=part, stats=tot, tokens_by_source=persrc, cuts=cuts, built_utc=time.strftime("%FT%TZ", time.gmtime())),
              open(f"{d}/CHUNK.json", "w"), indent=1)
    print("REELS_CHUNK_DONE", a.chunk, json.dumps(tot))


if __name__ == "__main__":
    main()
