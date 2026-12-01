#!/usr/bin/env python3
"""bpb_analysis.py - summarise <audit>/out/bpb_docs.jsonl (probe_bpb.py) per chunk / held-out set, audit 2026-12-01. CPU only.
Per set: docs, mean NLL/token (token-weighted), BPB (byte-weighted = sum NLL / ln2 / sum bytes), per-doc BPB p5/p50/p95.
Outliers per STAGES group, from the pooled per-doc BPB of that group's reel samples: robust z on log(BPB),
z = (log b - median) / (1.4826 * MAD); low tail z < -3, high tail z > +3 (about 0.13% each under a log-normal; the tails are read by hand).
Absolute flags: BPB < 0.25 (near-verbatim / templated text a 7B model predicts almost perfectly) and BPB > 1.6 (garbage, encoding damage,
other language; natural text under Saga-7B is ~0.5-1.1). Writes BPB_SUMMARY.json and TAILS.md (3 lowest + 3 highest docs per chunk, decoded)."""
import glob, json, math, os, collections
import numpy as np
from tokenizers import Tokenizer
AUD = "/opt/fd1t_audit_20261201"; HO = "/opt/fd1t/reels_s1/heldout"
DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", se="en_web", wiki="ref", sci="ref", ref_long="ref", bench_train="ref",
             zh="zh", zh_ref="zh", code="code", code_syn="code", math_web="math", math_syn="math", synth_misc="synth", synth_verified="synth",
             synth_v="synth", chat="chat", ifcons="charlevel")
tk = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
rows = [json.loads(l) for l in open(f"{AUD}/out/bpb_docs.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[r["name"]].append(r)


def dom(name): return (name[8:] if name.startswith("heldout_") else name.rsplit("_c", 1)[0])


grp_logs = collections.defaultdict(list)
for n, rs in by.items():
    if not n.startswith("heldout_"): grp_logs[DOM2G.get(dom(n), dom(n))] += [math.log(max(r["bpb"], 1e-4)) for r in rs]
gthr = {}
for g, v in grp_logs.items():
    v = np.asarray(v); med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826
    gthr[g] = dict(median_bpb=round(math.exp(med), 4), mad_log=round(mad, 4), low=round(math.exp(med - 3 * mad), 4), high=round(math.exp(med + 3 * mad), 4))
summ = {}
for n, rs in sorted(by.items()):
    b = np.asarray([r["bpb"] for r in rs]); nll = sum(r["nll"] for r in rs); nt = sum(r["ntok"] for r in rs); nb = sum(r["nbytes"] for r in rs)
    g = DOM2G.get(dom(n), dom(n)); th = gthr.get(g)
    summ[n] = dict(group=g, docs=len(rs), tokens=nt, nll_tok=round(nll / nt, 4), ppl_tok=round(math.exp(nll / nt), 3), bpb=round(nll / math.log(2) / nb, 4),
                   bytes_per_tok=round(nb / nt, 3), p5=round(float(np.percentile(b, 5)), 4), p50=round(float(np.percentile(b, 50)), 4), p95=round(float(np.percentile(b, 95)), 4),
                   frac_low_z=round(float((b < th["low"]).mean()), 4) if th else None, frac_high_z=round(float((b > th["high"]).mean()), 4) if th else None,
                   frac_abs_low=round(float((b < 0.25).mean()), 4), frac_abs_high=round(float((b > 1.6).mean()), 4))
json.dump(dict(group_thresholds=gthr, sets=summ), open(f"{AUD}/out/BPB_SUMMARY.json", "w"), indent=1, ensure_ascii=False)
# tails
samp = {}
md = ["# BPB tails (3 lowest / 3 highest per chunk; first ~500 chars of the scored text; \\n shown as ⏎)\n"]
for n, rs in sorted(by.items()):
    if n.startswith("heldout_"): continue
    if n not in samp:
        z = np.load(f"{AUD}/out/samples/{n}.npz"); zt, zo, zi = z["tok"], z["off"], z["idx"]   # read each array once (NpzFile re-reads per access)
        samp[n] = {int(i): zt[zo[j] + 1:zo[j + 1]][:2047] for j, i in enumerate(zi)}
    rs = sorted(rs, key=lambda r: r["bpb"]); md.append(f"\n## {n}  (group {summ[n]['group']}, BPB {summ[n]['bpb']}, p5 {summ[n]['p5']} / p50 {summ[n]['p50']} / p95 {summ[n]['p95']})\n")
    for lab, sel in (("LOW", rs[:3]), ("HIGH", rs[-3:][::-1])):
        for r in sel:
            t = tk.decode(samp[n][r["idx"]].astype(np.int64).tolist(), skip_special_tokens=False)[:500].replace("\n", "⏎").replace("`", "ˋ")
            md.append(f"- **{lab}** bpb={r['bpb']} ntok={r['ntok']} doclen={r['doclen']} idx={r['idx']}: `{t}`\n")
open(f"{AUD}/out/TAILS.md", "w").write("".join(md))
print(json.dumps(gthr, indent=1))
for n, s in summ.items(): print(n, json.dumps(s))
