#!/usr/bin/env python3
"""Mix v8 (2026-11-14) = v7 with the audit-27 repairs, the run shortened to 150B tokens (71,500 steps: stable to 57,200,
decay 14,300) and more weight on knowledge-dense verified text, for a start at step START.

Changes against v7
  renamed to <base>_v8 (build28.py repairs, /opt/data28/out; the v7 reels stay untouched):
    stack_edu_top    documents with >= 3 U+FFFD (lost GBK / EUC-KR bytes), binary blocks, or > 100k tokens dropped
    wiki13           table padding collapsed, a table row kept at most 3 times, degenerate documents dropped
    finemath13, se16, swallow_code   long documents that are mostly base64 / uuencode / hex dropped
    gen_reason, msol16_r1   leading "... put the answer (and only answer) inside \\boxed{}." line removed
    swallow_math_qa  navigation lines repeated in a document kept once, degenerate documents dropped
    b17_race_*, b17_mmlu_aux_*, b17_mmlupro_style_*, b17_coqa_c, mmlux23   documents matching RACE test / validation
                     passages (13-token index) dropped
  shares (stable): FineWeb-Edu 4+ 5% -> 9% (fwedu4_27 + new files fwedu4b_28), code27_kod 0.25% -> 0.4%,
           rc_hotpot27 0.5% -> 0.6%, rc_orca27 0.2% -> 0.3%, pg19_28 (cleaned whole books) 1% if built; WikiHow articles cs15_howto 0% -> 0.8% and
           the HellaSwag train format 0.05% -> 0.1% (HellaSwag 60 at step 26,000: weakest on everyday activities); the added
           share comes 50% from dclm13 (same topics as FineWeb-Edu), 20% cc_top (16% junk), 20% pes2o16, 10% sci_pdf;
           dclm16f (everyday web text, the HellaSwag / PIQA / BoolQ lever) keeps its full share, the general code pools what code27_kod takes
  repeat cap: as in v7 (CAP passes over the whole run), recomputed for the shorter run; tokens already consumed are
           the trainer's epoch counters under every name a domain had (v6 name before step 26,000, v7 name after).
           A domain whose reels are the same data on both workers (SHARED json, 100 of 150 on 2026-11-14: fwedu13,
           wiki13, swallow_code, finemath13, the b17 format sets ...) is read by both, each in its own order, so its
           passes are the SUM of both workers' reads; the cap applies to that real count (before: per-worker count)
The decay mix keeps the v7 structure apart from the renames and caps; it is to be redesigned before step 57,200.

usage: mix_v8.py collect8_w0.json collect8_w1.json v7.env out.env report.json START [CAP=4.0] [SHARED.json]
"""
import json, re, sys
c0, c1 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
v7, outp, repp = open(sys.argv[3]).read(), sys.argv[4], sys.argv[5]
START = int(sys.argv[6]); CAP = float(sys.argv[7]) if len(sys.argv) > 7 else 4.0
SH = set(json.load(open(sys.argv[8]))['shared']) if len(sys.argv) > 8 else set()
K = lambda d: 2 if d in SH else 1                                  # workers reading the same tokens of d
STEP = 256 * 4096; STABLE_END, DECAY = 57200, 14300
STABLE_LEFT, DECAY_TOK = (STABLE_END - START) * STEP, DECAY * STEP
ROW = 4097
mix = lambda key: {a: float(b) for a, b in (x.split('=') for x in re.search(key + r'="([^"]+)"', v7).group(1).split(','))}
ST, DE = mix('KF_MIX'), mix('KF_DECAY_MIX')
base = lambda d: d[:-3] if d.endswith('_v7') else d
v8both = set(c0['v8_tokens']) & set(c1['v8_tokens'])
only = (set(c0['v8_tokens']) | set(c1['v8_tokens'])) - v8both
if only: raise SystemExit(f'v8 repair built on one pod only: {sorted(only)}')
# held back after the pre-switch audit (2026-11-14 11:15): the wiki13 table rule removed a row seen more than 3 times
# in a document, which also removed header rows shared by many tables (election results per ward, season match
# tables): 463 of 2,856 tables headerless in 6,000 v8 docs, 0 in v7. wiki13 stays on its v7 reels until the rule is fixed.
HOLD = {'wiki13'}
v8both -= HOLD
name = lambda d: base(d) + '_v8' if base(d) in v8both else d
NEW = {k: v for k, v in dict(fwedu4b_28=0.045, pg19_28=0.01).items() if all((c['new_tokens'].get(k) or 0) > 0 for c in (c0, c1))}
TARGET = dict(fwedu4_27=0.045, code27_kod=0.004, rc_hotpot27=0.006, rc_orca27=0.003, cs15_howto=0.008, b17_hellaswag_c_v7=0.001, **NEW)
# who gives up the added knowledge text: dclm13 overlaps FineWeb-Edu's topics, cc_top had 16% junk; dclm16f (everyday,
# first-person, Q&A text: the HellaSwag / PIQA / BoolQ lever) keeps most of its share (topic sample 2026-11-14)
WEB = dict(dclm13_v7=0.5, cc_top_v7=0.2, pes2o16_v7=0.2, sci_pdf_v7=0.1)
# HellaSwag (2026-11-14, step 26,000): ActivityNet items 57.7, WikiHow 61.2, weakest on personal care, sports, everyday
# activities; the WikiHow articles (cs15_howto) were decay-only and the HellaSwag train format small, so both enter the
# stable mix; dclm16f (everyday web text) keeps its full share
CODE = ('code_v7', 'crane_code', 'swallow_code', 'stack_edu_top_v7')

def avail(d):
    vals = []
    for c in (c0, c1):
        if d in NEW: vals.append(c['new_tokens'][d])
        elif base(d) in v8both: vals.append(c['v8_tokens'][base(d)])
        else: vals.append(c['v7_tokens'].get(d))
    if any(v is None for v in vals): raise SystemExit(f'no data for {d}')
    return min(vals)
def consumed(d):
    """tokens of this content already read: v6 name (before 26,000) + v7 name (after); the larger of the two workers,
    or their sum when both read the same data (SHARED)"""
    ts = []
    for c in (c0, c1):
        t = 0
        e7 = (c['epochs_v7'] or {}).get(d, 0.0); t += e7 * ((c['v7_tokens'].get(d) or 0) // ROW) * ROW
        if base(d) != d:                                           # renamed in v7: its v6 reels were read under the base name
            e6 = (c['epochs_v6'] or {}).get(base(d), 0.0); t += e6 * ((c['v6_tokens'].get(base(d)) or 0) // ROW) * ROW
        ts.append(t)
    return sum(ts) if d in SH else max(ts)

st, de = dict(ST), dict(DE)
s0 = sum(st.values()); st = {d: w / s0 for d, w in st.items()}
code = sum(st[d] for d in CODE)
d_web = sum(TARGET[k] - st.get(k, 0) for k in TARGET if k != 'code27_kod'); d_code = TARGET['code27_kod'] - st.get('code27_kod', 0)
for d, f in WEB.items(): st[d] -= d_web * f
if min(st[d] for d in WEB) <= 0: raise SystemExit('a web pool went to zero')
for d in CODE: st[d] -= d_code * st[d] / code
for k, v in TARGET.items(): st[k] = v
A = {d: avail(d) for d in set(st) | set(de)}; C = {d: (0 if d in NEW else consumed(d)) for d in A}
empty = sorted(d for d, v in A.items() if not v)
if empty: raise SystemExit(f'no tokens on at least one pod for: {empty}')
capped = {}
for _ in range(50):
    s_tot, d_tot = sum(st.values()), sum(de.values()); changed = False
    for d in A:
        fut_d = de.get(d, 0) / d_tot * DECAY_TOK; fut_s = st.get(d, 0) / s_tot * STABLE_LEFT   # per worker
        ep = (C[d] + K(d) * (fut_s + fut_d)) / A[d]
        if ep > CAP + 1e-6:
            room = (CAP * A[d] - C[d]) / K(d)                       # per worker
            if room <= fut_d:
                if d in st and st[d] > 0: st[d] = 0.0
                if fut_d > 0: de[d] *= max(room, 0) / fut_d
            else:
                st[d] *= (room - fut_d) / fut_s
            capped[d] = round(ep, 2); changed = True
    if not changed: break
st = {d: w for d, w in st.items() if w > 0}; de = {d: w for d, w in de.items() if w > 0}
s_tot, d_tot = sum(st.values()), sum(de.values())
rep = {}
for d in sorted(set(ST) | set(DE) | set(NEW)):
    r = dict(name=name(d), v7_stable=round(ST.get(d, 0) / sum(ST.values()), 6), v7_decay=round(DE.get(d, 0) / sum(DE.values()), 6),
             v8_stable=round(st.get(d, 0) / s_tot, 6), v8_decay=round(de.get(d, 0) / d_tot, 6))
    if d in A:
        r.update(avail=A[d], shared=d in SH, consumed_epochs=round(C[d] / A[d], 3),
                 total_epochs=round((C[d] + K(d) * (st.get(d, 0) / s_tot * STABLE_LEFT + de.get(d, 0) / d_tot * DECAY_TOK)) / A[d], 3))
    if d in capped: r['capped_from'] = capped[d]
    rep[d] = r
fmt = lambda m, tot: ','.join(f'{name(d)}={w / tot:.6f}' for d, w in m.items())
doc = __doc__.strip().split('usage:')[0].strip()
lines = [f'# v8 of mix7b65.env, written by mix_v8.py for a start at step {START} (repeat cap {CAP}; 150B tokens: stable to {STABLE_END}, decay {DECAY})'] + \
        ['# ' + l for l in doc.split('\n')] + [f'KF_MIX="{fmt(st, s_tot)}"', f'KF_DECAY_MIX="{fmt(de, d_tot)}"']
open(outp, 'w').write('\n'.join(lines) + '\n')
json.dump(dict(start=START, cap=CAP, new=NEW, capped=capped, domains=rep), open(repp, 'w'), indent=1)
print("MIX_V8", outp, "stable", len(st), "decay", len(de), "new", NEW, "shared", len(SH), "capped", capped)
