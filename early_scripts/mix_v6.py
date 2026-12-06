"""mix7b65_v5.env -> mix7b65_v6.env (2026-11-13). Follows the step-18,500 eval of the two-worker mean: math and code up,
MMLU up, MMLU-Pro flat, ARC-Challenge and PIQA slightly down, OpenBookQA flat (it had no format set at all).

Added (data23, build23.py; human-written train splits only, every source sample-audited, 13-token decontaminated):
  obqa23   OpenBookQA train + validation in its scoring layout, with and without the science fact, lettered   3 passes
  arcx23   ARC train + validation re-shuffled, SciQ in the ARC layout, ScienceQA natural science, QuaRTz      3 passes
  phys23   PIQA lettered, ROPES, Cosmos QA, ROCStories                                                        2 passes
  mmlux23  the 59,500 MMLU auxiliary_train questions that b17_mmlu_aux did not use, ReClor, ScienceQA
           language / social science                                                                          2 passes
Removed: b17_qasc_c (the QASC audit of this round: 9 of 30 answers wrong, ambiguous or placeholders).
Everything else keeps its relative share (scaled by the printed factor). The decay mix is not changed.
usage: mix_v6.py mix7b65_v5.env mix7b65_v6.env START_STEP SIZES.json     SIZES: per-worker tokens of the four new domains"""
import json, re, sys
src, dst, start, sizes = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))
T = (76800 - start) * 1048576
NEW = dict(obqa23=3.0, arcx23=3.0, phys23=2.0, mmlux23=2.0); REMOVE = ['b17_qasc_c']
env = open(src).read()
m = re.search(r'KF_MIX="(.*?)"', env); old = {k: float(v) for k, v in (x.split('=') for x in m.group(1).split(','))}
tot = sum(old.values()); old = {k: v / tot for k, v in old.items()}
assert not [d for d in NEW if d not in sizes], 'size missing'; assert not [d for d in NEW if d in old], 'a NEW domain is already in the mix'
assert not [d for d in REMOVE if d not in old], 'a REMOVE domain is not in the mix'
new = {d: p * sizes[d] / T for d, p in NEW.items()}; S = sum(new.values())
rest = {d: v for d, v in old.items() if d not in REMOVE}; R = sum(rest.values())
mix = {d: v / R * (1 - S) for d, v in rest.items()}; mix.update(new)
assert abs(sum(mix.values()) - 1) < 1e-9 and min(mix.values()) > 0
out = env.replace(m.group(0), 'KF_MIX="' + ','.join(f'{d}={w:.6f}' for d, w in mix.items()) + '"', 1)
out = f'# v6 of mix7b65.env, written by mix_v6.py for a start at step {start} (its docstring lists every change)\n' + out.split('\n', 1)[1]
open(dst, 'w').write(out)
print(f'added {len(new)} domains = {100 * S:.4f}% of the stable mix, removed {REMOVE} ({100 * sum(old[d] for d in REMOVE):.4f}%); the other {len(rest)} domains scaled by {(1 - S) / R:.5f}')
for d in new: print(f'  {d:10s} {sizes[d] / 1e6:6.2f} M tokens x {NEW[d]:.0f} passes -> {100 * new[d]:.4f}%')
