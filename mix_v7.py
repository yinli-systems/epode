#!/usr/bin/env python3
"""Mix v7 (2026-11-14) = v6 with the repairs of the decoded-sample audit, for a start at step START.

Changes against v6
  renamed to <domain>_v7 (repaired copies under /opt/data26/out, built by build26.py; the old reels stay untouched):
    stack_edu_top    FIM-permuted documents (~48%, literal <|fim_*|> text) restored to normal order
    tulu_sft         documents with a canned refusal removed
    gen_reason       leading prompt line "Return your final response within \\boxed{}." removed
    b17_hellaswag_c  lm-eval preprocessing applied ([header]/[title]/[step] markers)
    b17_medmcqa_*    rationale letter that contradicts the reshuffled key removed
    phys23           Penn-Treebank spacing undone
    and every domain holding a document of the contamination blocklists (decon18_blocklist*.json: AIME 2025/2026,
    LiveCodeBench, HLE, BBEH, SimpleQA matches) with those documents dropped; nccmath16 keeps its first 4 files only
  dropped: gsmx19_cot, gsmx19_native (perturbed GSM8K problems that contradict their own solutions),
           b17c_triviaqa_c (answers are random Wikipedia redirect aliases), b17_cot_strategyqa_c (letter-spaced
           rationales), bench_mbpp from the decay mix (holds 105 of the 154 MBPP+ problems)
  added (build27.py, audited 30 items each, decontaminated incl. RACE test): fwedu4_27 (FineWeb-Edu int_score >= 4 from
           files the run had not used) 5% of the stable mix, taken from dclm13 + dclm16f in proportion; reading
           comprehension rc_hotpot27 (HotpotQA with its human supporting facts) 0.5%, rc_orca27 (SlimOrca passage items
           with explanations) 0.2%, rc_narr27 (NarrativeQA), rc_dream27 (DREAM), rc_c327 (C3, Chinese) 0.02% each;
           code27_kod (build27_code.py: KodCode-V1 problems whose unit tests we re-ran in a sandbox: pass with the solution,
           fail with a stub) 0.25%, taken from the general code pools (code, crane_code, swallow_code, stack_edu_top) in proportion
  repeat cap: every domain is seen at most CAP times over the whole run (tokens already consumed, read from the
           trainer's per-domain epoch counters on both workers, plus the planned rest of the stable phase and the
           decay phase), by lowering its share; the trainer renormalizes the weights.
The decay mix keeps its v6 structure apart from the renames, drops and caps; it is to be redesigned before step 76,800.

usage: mix_v7.py collect_w0.json collect_w1.json v6.env out.env report.json [START=25000] [CAP=4.0]
"""
import json, re, sys
c0, c1 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
v6, outp, repp = open(sys.argv[3]).read(), sys.argv[4], sys.argv[5]
START = int(sys.argv[6]) if len(sys.argv) > 6 else 25000; CAP = float(sys.argv[7]) if len(sys.argv) > 7 else 4.0
STEP = 256 * 4096; STABLE_END, DECAY = 76800, 19200
STABLE_LEFT, DECAY_TOK = (STABLE_END - START) * STEP, DECAY * STEP
ROW = 4097

def mix(key):
    pairs = [(a, float(b)) for a, b in (x.split('=') for x in re.search(key + r'="([^"]+)"', v6).group(1).split(','))]
    return dict(pairs)
ST, DE = mix('KF_MIX'), mix('KF_DECAY_MIX')
DROP_ST = {'gsmx19_cot', 'gsmx19_native', 'b17c_triviaqa_c', 'b17_cot_strategyqa_c'}
DROP_DE = {'bench_mbpp'} | DROP_ST
built = set(c0['new_tokens']) & set(c1['new_tokens'])            # repaired on both shards
missing = (set(c0['new_tokens']) | set(c1['new_tokens'])) - built
if missing: raise SystemExit(f'built on one pod only: {sorted(missing)}')
name = lambda d: d + '_v7' if d in built else d

# tokens available per domain: the smaller shard (both workers sample their own shard)
def avail(d):
    vals = [c['new_tokens'][d] if d in built else c['old_tokens'][d] for c in (c0, c1)]
    if any(v is None for v in vals): raise SystemExit(f'no data for {d}')
    return min(vals)
# tokens already consumed (old name; counters are epochs of the old pool): the larger of the two workers
def consumed(d):
    out = 0
    for c in (c0, c1):
        e = (c['epochs'] or {}).get(d, 0.0); old = c['old_tokens'].get(d) or 0
        out = max(out, e * (old // ROW) * ROW)
    return out

st = {d: w for d, w in ST.items() if d not in DROP_ST}; de = {d: w for d, w in DE.items() if d not in DROP_DE}
# new sets (build27.py): stable share of the final mix before the repeat cap; DCLM web gives up what FineWeb-Edu-4 takes
s0 = sum(st.values()); st = {d: w / s0 for d, w in st.items()}
NEW = dict(fwedu4_27=0.05, rc_hotpot27=0.005, rc_orca27=0.002, rc_narr27=0.0002, rc_dream27=0.0002, rc_c327=0.0002, code27_kod=0.0025)
CODE = ('code', 'crane_code', 'swallow_code', 'stack_edu_top')          # general code pools give up what code27_kod takes
new27 = set(c0['new27']) & set(c1['new27'])
if set(NEW) - new27: raise SystemExit(f'new sets missing on a pod: {sorted(set(NEW) - new27)}')
dclm = st['dclm13'] + st['dclm16f']
for d in ('dclm13', 'dclm16f'): st[d] -= NEW['fwedu4_27'] * st[d] / dclm
code = sum(st[d] for d in CODE)
for d in CODE: st[d] -= NEW['code27_kod'] * st[d] / code
for d, w in NEW.items(): st[d] = w                                    # the reading sets add ~0.76% on top; all renormalised below
def avail27(d): return min(c['new27'][d] for c in (c0, c1))
A = {d: (avail27(d) if d in NEW else avail(d)) for d in set(st) | set(de)}; C = {d: (0 if d in NEW else consumed(d)) for d in A}
empty = sorted(d for d, v in A.items() if not v)
if empty: raise SystemExit(f'no tokens on at least one pod for: {empty}')
capped = {}
for _ in range(50):                                                # caps change the normalisation: iterate to a fixed point
    s_tot, d_tot = sum(st.values()), sum(de.values()); changed = False
    for d in A:
        fut_d = de.get(d, 0) / d_tot * DECAY_TOK
        fut_s = st.get(d, 0) / s_tot * STABLE_LEFT
        ep = (C[d] + fut_s + fut_d) / A[d]
        if ep > CAP + 1e-6:
            room = CAP * A[d] - C[d]                               # tokens this domain may still contribute
            if room <= fut_d:                                      # decay alone is too much: scale decay, stable to 0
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
    r = dict(name=name(d), v6_stable=round(ST.get(d, 0), 6), v6_decay=round(DE.get(d, 0), 6),
             v7_stable=round(st.get(d, 0) / s_tot, 6), v7_decay=round(de.get(d, 0) / d_tot, 6))
    if d in A:
        r.update(avail=A[d], consumed_epochs=round(C[d] / A[d], 3),
                 total_epochs=round((C[d] + st.get(d, 0) / s_tot * STABLE_LEFT + de.get(d, 0) / d_tot * DECAY_TOK) / A[d], 3))
    if d in capped: r['capped_from'] = capped[d]
    if d in DROP_ST | DROP_DE: r['dropped'] = True
    rep[d] = r
fmt = lambda m, tot: ','.join(f'{name(d)}={w / tot:.6f}' for d, w in m.items())
head = [l for l in v6.split('\n') if l.startswith('#')]
doc = __doc__.strip().split('usage:')[0].strip()
lines = [f'# v7 of mix7b65.env, written by mix_v7.py for a start at step {START} (repeat cap {CAP})'] + ['# ' + l for l in doc.split('\n')] + head[1:] + [
    f'KF_MIX="{fmt(st, s_tot)}"', f'KF_DECAY_MIX="{fmt(de, d_tot)}"']
open(outp, 'w').write('\n'.join(lines) + '\n')
json.dump(dict(start=START, cap=CAP, capped=capped, domains=rep), open(repp, 'w'), indent=1)
print('MIX_V7', outp, 'stable', len(st), 'decay', len(de), 'capped', capped)
