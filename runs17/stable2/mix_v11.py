#!/usr/bin/env python3
"""Stable mix v11 for the continued pretraining of Saga 7B on one worker (pod M), from step S0 for D steps.

Base: the shares of mix v10d, the most closely audited mix (three decoded-sample passes, 2026-11-15). Changes:
  dropped   code27_kod (48% "Solution:" layouts and 19% pass-only stubs: the source of placeholder HumanEval answers);
            its share goes to the general-web increase below
  web up    general web is the HellaSwag / PIQA lever (the two weakest tasks against the 7B tier): dclm16f 0.079 -> 0.10,
            dclm13 0.035 -> 0.07 (8.75B tokens, 0.35 passes read), WikiHow articles cs15_howto to its cap;
            paid for by fwedu4_27 / fwedu4b_28 0.074 -> 0.060 each (they would otherwise pass once in full)
  mid39     the verified mid-training sets (reports/mid39_data.md; both worker halves are on this pod): one pass each,
            maths write-ups half a pass (their terse chains shortened GSM8K answers in the mid-training run);
            the four *_f36 sets come from the mid39 copies (both halves) instead of the v10d single halves
  repeats   read so far = mix_v10d_report.json at step 35,500; one worker now, so each domain is read once per token
            (no factor 2 for shared domains); no domain above CAP passes in total, small sets (< SMALL tokens) at most
            DCAP further passes
usage: mix_v11.py <mix7b65_v10d.env> <mix_v10d_report.json> <S0> <D> <out_dir>
Writes <out_dir>/mix7b65_v11.env, mix_v11_report.json and <out_dir>/reels_v11 (symlinks).
"""
import glob, json, os, re, sys

env, rep = open(sys.argv[1]).read(), json.load(open(sys.argv[2]))['domains']
S0, D, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
R = '/opt/keyframe-v12-20261106'; MID = '/opt/data39/mid39'
STEP = 256 * 4096; CAP, DCAP, SMALL = 4.0, 1.0, 300e6
TOT = D * STEP
st = {a: float(b) for a, b in (x.split('=') for x in re.search(r'^KF_MIX="([^"]+)"', env, re.M).group(1).split(','))}
F36 = {'law29_f36', 'rev30_f36', 'aqua30_f36', 'dis36_f36'}
tg = {d: w for d, w in st.items() if d != 'code27_kod' and d not in F36}
tg.update({'dclm16f_v7': 0.100, 'dclm13_v7': 0.070, 'fwedu4_27': 0.060, 'fwedu4b_28': 0.060, 'cs15_howto': 0.006})


def tokens(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) / 2


avail = {d: rep[d]['avail'] for d in tg}
cons = {d: rep[d]['read_so_far'] * avail[d] for d in tg}
capped = {}
for _ in range(60):
    s = sum(tg.values()); ch = False
    for d in tg:
        fut = tg[d] / s * TOT
        lim = CAP * avail[d] - cons[d]
        if avail[d] < SMALL:
            lim = min(lim, DCAP * avail[d])
        if fut > lim * 1.0005:
            capped[d] = round(fut / avail[d], 2); tg[d] *= max(lim, 0) / fut; ch = True
    if not ch:
        break
# mid39: absolute token targets (passes x both halves), taken out of the total before the replay shares are normalised
HALF = {'gsm8k_m39', 'math_m39c', 'omr_m39j', 'omr_m39j2'}
mid = {}
for k in sorted(os.listdir(MID)):
    t = tokens(f'{MID}/{k}')
    if t > 8193:
        mid[k] = (0.5 if k in HALF else 1.0) * t / TOT
ms = sum(mid.values())
s = sum(tg.values())
mix = {d: w / s * (1 - ms) for d, w in tg.items() if w > 1e-9}
# re-check the caps after the rescale (the replay total shrank by the mid39 share, so no domain grew)
rows, bad = [], []
reels = f'{out}/reels_v11'; os.makedirs(reels, exist_ok=True)
for d, w in sorted({**mix, **mid}.items(), key=lambda x: -x[1]):
    src = f'{MID}/{d}' if d in mid else os.path.realpath(f'{R}/reels_7b65/{d}')
    if not glob.glob(f'{src}/*.u16'):
        bad.append(f'no data for {d} ({src})'); continue
    link = f'{reels}/{d}'
    if os.path.islink(link) and os.readlink(link) != src:
        os.unlink(link)
    if not os.path.islink(link):
        os.symlink(src, link)
    av = tokens(src) if d in mid else avail[d]; rd = 0.0 if d in mid else cons[d] / av; p = w * TOT / av
    if rd + p > CAP * 1.001:
        bad.append(f'{d}: {rd + p:.2f} passes in total')
    rows.append(dict(domain=d, part='mid39' if d in mid else 'replay', v10d=round(st.get(d, 0.0), 6), v11=round(w, 6),
                     avail=int(av), read_so_far=round(rd, 3), new_passes=round(p, 3), total_passes=round(rd + p, 3),
                     **({'capped_from': capped[d]} if d in capped else {})))
if bad:
    print('\n'.join(bad)); raise SystemExit('MIX_FAIL')
mixs = ','.join(f'{r["domain"]}={r["v11"]:.6f}' for r in rows)
doc = __doc__.strip().split('usage:')[0].strip()
open(f'{out}/mix7b65_v11.env', 'w').write('\n'.join(
    [f'# stable mix v11 written by runs17/stable2/mix_v11.py: from step {S0}, {D} steps, one worker'] +
    ['# ' + l for l in doc.split('\n')] + [f'KF_MIX="{mixs}"', f'KF_DECAY_MIX="{mixs}"']) + '\n')
json.dump(dict(S0=S0, D=D, cap=CAP, small_cap=DCAP, mid39_share=round(ms, 5), capped=capped, domains=rows),
          open(f'{out}/mix_v11_report.json', 'w'), indent=1)
grp = lambda pat: sum(r['v11'] for r in rows if re.search(pat, r['domain']))
print(f'MIX_V11 {len(rows)} domains, sum {sum(r["v11"] for r in rows):.6f}, mid39 {ms:.4f}, capped {len(capped)}')
print(f'  general web (dclm, cc_top, life29, howto) {grp("^(dclm|cc_top|life29|cs15_howto)"):.3f}  fwedu {grp("^fwedu"):.3f}  '
      f'wiki/papers/books {grp("^(wiki13|pes2o|sci_pdf|pg19|wikilead)"):.3f}  code {grp("code|swe16|stack_edu"):.3f}  '
      f'maths {grp("math|msol|gsm|omr"):.3f}  zh {grp("^(zh|edu_zh)"):.3f}')
for r in rows[:14]:
    print(f"  {r['domain']:22s} {r['v10d']:.4f} -> {r['v11']:.4f}  read {r['read_so_far']:.2f} + {r['new_passes']:.2f}")
print('  max total passes:', max(rows, key=lambda r: r['total_passes'])['domain'], max(r['total_passes'] for r in rows))
