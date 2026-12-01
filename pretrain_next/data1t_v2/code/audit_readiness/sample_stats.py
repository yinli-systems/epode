#!/usr/bin/env python3
"""sample_stats.py - CPU statistics on the random reel samples saved by verify_reels_fast.py (<audit>/out/samples/<chunk>.npz,
first <=8192 tokens of each sampled doc), audit 2026-12-01. READ-ONLY on data; writes <audit>/out/SAMPLE_STATS.json.
 * repetition: rep-4gram = 1 - distinct/total token 4-grams per doc (docs with >=64 tokens); "same line 3x in a row" = doc has >=3
   consecutive identical non-blank lines of >=8 characters (short lines such as "}" or "end" are ignored); docs <50 tokens (sample).
 * decontamination spot-check: the CURRENT master 13-gram index (/opt/fd1t/decon/master_index13.npz, v2 merge, 120 sets) applied with
   decontam.py's exact drop rule (benchmark item >=1 hit after the CJK/short-word guards; held-out LM sets vs_lm_*/vs_probes_eot_doc need
   >=20) to the decoded sample text. Any doc that would be dropped now is a residual contaminated doc; sets reported per chunk.
 * which _used shards were decontaminated before the v2 index (master_index13.npz mtime) - their docs never saw the 16 added sets."""
import glob, json, os, sys, collections, time
import numpy as np
sys.path.insert(0, "/opt/fd1t/code/pipeline")
import decontam as DC
from tokenizers import Tokenizer
AUD = "/opt/fd1t_audit_20261201"; R = "/opt/fd1t/reels_s1"
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
z = np.load("/opt/fd1t/decon/master_index13.npz"); G, BN, NAMES = z["grams"], z["bench"], z["names"]
V2_EXTRA = set(json.load(open("/opt/fd1t/decon/master_index13.v2merge.meta.json"))["extra_sets"])
IDX_T = os.path.getmtime("/opt/fd1t/decon/master_index13.npz")


def decon_hits(text, cache):
    g, w = DC.grams(text, cache)
    if not len(g): return 0, []
    pos = np.searchsorted(G, g); pos[pos >= len(G)] = 0; m = G[pos] == g
    if not m.any(): return 0, []
    N = DC.N
    cjk = np.fromiter((len(x) == 1 and '㐀' <= x <= '鿿' for x in w), bool, len(w)); cs = np.r_[0, np.cumsum(cjk)]; win = (cs[N:] - cs[:-N]) == N
    nxt = np.zeros(len(m), bool); nxt[:max(0, len(m) - N)] = m[N:]; m = m & (~win | nxt)
    short = np.fromiter((len(x) <= 2 and not ('㐀' <= x[:1] <= '鿿') for x in w), bool, len(w)); ss = np.r_[0, np.cumsum(short)]
    m = m & ((ss[N:] - ss[:-N]) < N - 2)
    h = int(m.sum())
    if h == 0: return 0, []
    bn = [str(x) for x in NAMES[BN[pos[m]]]]
    strict = sum(1 for x in bn if not x.startswith(('vs_lm_', 'vs_probes_eot_doc')))
    drop = strict >= 1 or (h - strict) >= DC.LM_MIN_HITS
    i = int(np.flatnonzero(m)[0])
    return (h if drop else 0), ([collections.Counter(bn).most_common(3), ' '.join(w[max(0, i - 5):i + N + 5])] if drop else [])


def line3(text):
    prev = None; run = 0
    for l in text.split("\n"):
        s = l.strip()
        if not s: continue
        if s == prev and len(s) >= 8:
            run += 1
            if run >= 3: return True
        else:
            prev = s; run = 1
    return False


out = dict(created_utc=time.strftime("%FT%TZ", time.gmtime()), index="master_index13.npz", index_sets=int(len(NAMES)), v2_extra_sets=sorted(V2_EXTRA), chunks={})
for f in sorted(glob.glob(f"{AUD}/out/samples/*.npz")):
    name = os.path.basename(f)[:-4]; s = np.load(f); off = s["off"]; tok = s["tok"]; cache = {}
    rep4 = []; rep4w = []; l3 = 0; lt50 = 0; dropped = 0; dsets = collections.Counter(); dex = []; only_v2 = 0; n = len(off) - 1
    for j in range(n):
        ids = tok[off[j] + 1:off[j + 1]].astype(np.uint64)
        if len(ids) < 50: lt50 += 1
        if len(ids) >= 64:
            k = (ids[:-3] << np.uint64(48)) | (ids[1:-2] << np.uint64(32)) | (ids[2:-1] << np.uint64(16)) | ids[3:]
            r = 1 - len(np.unique(k)) / len(k); rep4.append(r); rep4w.append(len(k))
        txt = tk.decode(ids.astype(np.int64).tolist(), skip_special_tokens=True)
        if line3(txt): l3 += 1
        h, info = decon_hits(txt, cache)
        if h:
            dropped += 1; sets = [b for b, _ in info[0]]; dsets.update(sets)
            if all(b in V2_EXTRA for b in sets): only_v2 += 1
            if len(dex) < 5: dex.append(dict(idx=int(s["idx"][j]), hits=h, sets=info[0], span=info[1][:300]))
    rep4 = np.asarray(rep4); rep4w = np.asarray(rep4w)
    out["chunks"][name] = dict(n=n, rep4_mean=round(float(rep4.mean()), 4) if len(rep4) else None, rep4_tokw=round(float((rep4 * rep4w).sum() / rep4w.sum()), 4) if len(rep4) else None,
                               rep4_p95=round(float(np.percentile(rep4, 95)), 4) if len(rep4) else None, frac_rep4_gt_0p5=round(float((rep4 > 0.5).mean()), 4) if len(rep4) else None,
                               line3x_rate=round(l3 / n, 4), frac_lt50_sample=round(lt50 / n, 4),
                               decon_residual_docs=dropped, decon_residual_rate=round(dropped / n, 5), decon_sets=dict(dsets.most_common(10)),
                               decon_only_v2_extra=only_v2, decon_examples=dex)
    print(time.strftime("%H:%M:%S"), name, json.dumps({k: v for k, v in out["chunks"][name].items() if k != "decon_examples"}, ensure_ascii=False), flush=True)
# shards decontaminated before the v2 index
pre = {}
for f in sorted(glob.glob(f"{R}/_used/*.txt")):
    d = os.path.basename(f)[:-4]; ps = [l.strip() for l in open(f) if l.strip()]
    if not ps: continue
    old = [p for p in ps if os.path.exists(p + ".cdone") and os.path.getmtime(p + ".cdone") < IDX_T]
    pre[d] = dict(shards=len(ps), decon_before_v2_index=len(old), frac=round(len(old) / len(ps), 3))
out["shards_decon_before_v2_index"] = pre
out["v2_index_mtime_utc"] = time.strftime("%FT%TZ", time.gmtime(IDX_T))
json.dump(out, open(f"{AUD}/out/SAMPLE_STATS.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(pre))
