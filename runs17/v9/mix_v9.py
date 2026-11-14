#!/usr/bin/env python3
"""Mix v9 = v8 plus the weakness-fix sets of reports/weakness_saga7b_27000.md, for a start at
step START: everyday-life text (life29), law (law29), verified rationales (med30, aqua30, long30, rev30, dis30, moral30,
yn30, var30). The shares are runs17/weak/mix_v9_delta.json: new domains (stable / decay share, the old sets they
replace), changed shares of existing domains; every other domain is scaled so each mix sums to 1.

Rules carried over from v8
  repeat cap CAP passes over the whole run (150B tokens: stable to 57,200, decay 14,300); tokens already read are the
  trainer's cumulative per-name epoch counters, summed over the names a domain had (v6 name before 26,000, v7 name
  26,000-27,000, v8 name after); a domain whose reels are the same data on both workers (SHARED json, v7 names; a
  build28 repair <base>_v8 of a shared base is shared too) counts both workers' reads.
  The new v9 sets are per-worker halves (split by text hash): not shared, available = the smaller half.
Checks: every changed share's old value must match the v8 env (the delta was computed on this env); every new set has
tokens on both pods; replaced domains leave both mixes.

usage: mix_v9.py collect9_w0.json collect9_w1.json v8.env delta.json out.env report.json START [CAP=4.0] [SHARED.json]
"""
import fnmatch, json, re, sys
c0, c1 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
v8txt, delta, outp, repp = open(sys.argv[3]).read(), json.load(open(sys.argv[4])), sys.argv[5], sys.argv[6]
START = int(sys.argv[7]); CAP = float(sys.argv[8]) if len(sys.argv) > 8 else 4.0
SH = set(json.load(open(sys.argv[9]))['shared']) if len(sys.argv) > 9 else set()
STEP = 256 * 4096; STABLE_END, DECAY = 57200, 14300
STABLE_LEFT, DECAY_TOK = (STABLE_END - START) * STEP, DECAY * STEP
ROW = 4097
mix = lambda key: {a: float(b) for a, b in (x.split('=') for x in re.search(key + r'="([^"]+)"', v8txt).group(1).split(','))}
ST, DE = mix('KF_MIX'), mix('KF_DECAY_MIX')
st = {d: w / sum(ST.values()) for d, w in ST.items()}; de = {d: w / sum(DE.values()) for d, w in DE.items()}
NEWD = delta['new_domains']
def shared(d):
    return d in SH or (d.endswith('_v8') and (d[:-3] in SH or d[:-3] + '_v7' in SH))
K = lambda d: 2 if shared(d) else 1
for n in NEWD:
    if not all((c['new_tokens'].get(n) or 0) > 0 for c in (c0, c1)): raise SystemExit(f'new set {n} missing on a pod')
    if n in st or n in de: raise SystemExit(f'new set {n} already in the v8 mix')
# targets: new sets, changed existing shares (old value checked against this env), replaced sets -> 0
T = {'stable': {}, 'decay': {}}
for n, v in NEWD.items():
    T['stable'][n], T['decay'][n] = v['stable'], v['decay']
for phase, cur in (('stable', st), ('decay', de)):
    for key, (old, new) in delta['changed_existing'][phase].items():
        ds = [d for d in cur if fnmatch.fnmatch(d, key)] if '*' in key else [key]
        if not ds: raise SystemExit(f'{phase}: no domain matches {key}')
        for d in ds:
            if isinstance(old, (int, float)) and abs(cur.get(d, 0.0) - old) > 2e-6:
                raise SystemExit(f'{phase} {d}: delta says {old}, v8 env has {cur.get(d, 0.0):.6f}')
            T[phase][d] = float(new)
REPL = {r for v in NEWD.values() for r in v['replaces']}
for phase, cur in (('stable', st), ('decay', de)):
    for d in REPL:
        if d in cur: T[phase][d] = 0.0
def renorm(cur, tg):
    fixed = sum(tg.values()); rest = {d: w for d, w in cur.items() if d not in tg}
    f = (1 - fixed) / sum(rest.values())
    out = {d: w * f for d, w in rest.items()}; out.update({d: w for d, w in tg.items() if w > 0}); return out, f
st, f_st = renorm(st, T['stable']); de, f_de = renorm(de, T['decay'])

row = lambda t: ((t or 0) // ROW) * ROW
def avail(d):
    vals = [(c['new_tokens'][d] if d in NEWD else c['v8_tokens'].get(d)) for c in (c0, c1)]
    if any(v is None for v in vals): raise SystemExit(f'no data for {d}')
    return min(vals)
def consumed(d):
    if d in NEWD: return 0
    ts = []
    for c in (c0, c1):
        e6, e7, e8 = (c['epochs_v6'] or {}), (c['epochs_v7'] or {}), (c['epochs_v8'] or {})
        t = e8.get(d, 0.0) * row(c['v8_tokens'].get(d))
        if d.endswith('_v8'):                                       # v8 repair: read as its v7 name 26,000-27,000 ...
            b = d[:-3]; m = b + '_v7' if b + '_v7' in c['v7_tokens'] else (b if b in c['v7_tokens'] else None)
            if m: t += e7.get(m, 0.0) * row(c['v7_tokens'][m])
            if m and m.endswith('_v7') and b in c['v6_tokens']: t += e6.get(b, 0.0) * row(c['v6_tokens'][b])   # ... and as v6 name
        elif d.endswith('_v7') and d[:-3] in c['v6_tokens']:
            t += e6.get(d[:-3], 0.0) * row(c['v6_tokens'][d[:-3]])
        ts.append(t)
    return sum(ts) if shared(d) else max(ts)
A = {d: avail(d) for d in set(st) | set(de)}; C = {d: consumed(d) for d in A}
empty = sorted(d for d, v in A.items() if not v)
if empty: raise SystemExit(f'no tokens on at least one pod for: {empty}')
capped = {}
for _ in range(50):
    s_tot, d_tot = sum(st.values()), sum(de.values()); changed = False
    for d in A:
        fut_d = de.get(d, 0) / d_tot * DECAY_TOK; fut_s = st.get(d, 0) / s_tot * STABLE_LEFT   # per worker
        ep = (C[d] + K(d) * (fut_s + fut_d)) / A[d]
        if ep > CAP + 1e-6:
            room = (CAP * A[d] - C[d]) / K(d)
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
for d in sorted(set(ST) | set(DE) | set(NEWD)):
    r = dict(v8_stable=round(ST.get(d, 0) / sum(ST.values()), 6), v8_decay=round(DE.get(d, 0) / sum(DE.values()), 6),
             v9_stable=round(st.get(d, 0) / s_tot, 6), v9_decay=round(de.get(d, 0) / d_tot, 6))
    if d in A:
        r.update(avail=A[d], shared=shared(d), consumed_epochs=round(C[d] / A[d], 3),
                 total_epochs=round((C[d] + K(d) * (st.get(d, 0) / s_tot * STABLE_LEFT + de.get(d, 0) / d_tot * DECAY_TOK)) / A[d], 3))
    if d in capped: r['capped_from'] = capped[d]
    rep[d] = r
fmt = lambda m, tot: ','.join(f'{d}={w / tot:.6f}' for d, w in m.items())
doc = __doc__.strip().split('usage:')[0].strip()
lines = [f'# v9 of mix7b65.env, written by mix_v9.py for a start at step {START} (repeat cap {CAP}; 150B tokens: stable to {STABLE_END}, decay {DECAY})'] + \
        ['# ' + l for l in doc.split('\n')] + [f'KF_MIX="{fmt(st, s_tot)}"', f'KF_DECAY_MIX="{fmt(de, d_tot)}"']
open(outp, 'w').write('\n'.join(lines) + '\n')
json.dump(dict(start=START, cap=CAP, scale_stable=f_st, scale_decay=f_de, new=list(NEWD), replaced=sorted(REPL),
               capped=capped, domains=rep), open(repp, 'w'), indent=1)
print('MIX_V9', outp, 'stable', len(st), 'decay', len(de), 'others scaled by', round(f_st, 4), '/', round(f_de, 4),
      'capped', capped)
