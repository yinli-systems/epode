#!/usr/bin/env python3
"""Format-data ablation, arm B mix (2026-11-23). Arm A = Mid-2 (runs7b/mid41cfg/mix_mid41.env), whose 26 answer-format
domains (group "fmt" in mix_mid41_report.json, 3.5% of tokens: templated benchmark-train items, MCQ letter data, ...)
are removed here; every other domain keeps its relative share (scaled by 1 / 0.965). Everything else about the run (start
state = CPT step 8,000, LR schedule, seed, stop step, reels) is the same as arm A.
usage: make_armB_mix.py OUT_ENV"""
import json, re, sys
R = '/opt/keyframe-v12-20261106/runs7b/'
rep = json.load(open(R + 'mid41cfg/mix_mid41_report.json'))
fmt = {d['domain'] for d in rep['domains'] if d['group'] == 'fmt'}
env = open(R + 'mid41cfg/mix_mid41.env').read()
out = ['# Ablation arm B: mix_mid41 without the 26 answer-format domains (group fmt, 3.5%); other shares scaled by 1 / 0.965.']
for key in ('KF_MIX', 'KF_DECAY_MIX'):
    pairs = [p.split('=') for p in re.search(key + r'="([^"]+)"', env).group(1).split(',')]
    keep = [(d, float(s)) for d, s in pairs if d not in fmt]; tot = sum(s for _, s in keep)
    out.append(f'{key}="' + ','.join(f'{d}={s / tot:.6f}' for d, s in keep) + '"')
    print(key, 'removed', len(pairs) - len(keep), 'domains, kept share', round(tot, 6))
open(sys.argv[1], 'w').write('\n'.join(out) + '\n')
print('ARMB_MIX', sorted(fmt))
