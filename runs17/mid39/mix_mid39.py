#!/usr/bin/env python3
"""Build the mid39 mid-training mix for Saga 7B on one worker (pod M), approved.

Replay (75%): the audited decay mix v10d (KF_DECAY_MIX of mix7b65_v10d.env) with its proportions kept, minus code27_kod
(placeholder-stub code, the source of HumanEval "pass" completions) and minus the four *_f36 sets, which come from mid39
with both worker halves instead.
mid39 (the rest, ~25%): token targets from reports/mid39_data.md section 4 (passes x per-worker tokens). Both worker
halves are on this pod, so each target is met with about half the passes the report planned.

Writes <out>/mix_mid39.env (KF_MIX=...) and a reels directory of symlinks, and prints per-domain passes; fails when any
domain would pass more than CAP times in the run.
usage: mix_mid39.py <steps> <tokens_per_step> <out_dir>
"""
import glob
import json
import os
import subprocess
import sys

R = '/opt/keyframe-v12-20261106'
MID = '/opt/data39/mid39'
REPLAY_REELS = f'{R}/reels_7b65'
CAP = 4.0
REPLAY_SHARE = 0.75
DROP = {'code27_kod', 'law29_f36', 'rev30_f36', 'aqua30_f36', 'dis36_f36'}
# passes over ONE worker half, as planned in reports/mid39_data.md (target tokens = passes x half size)
PASSES = dict(dqa_nvagr_m39=2, law29_f36=1, rev30_f36=2, mcq_en_m39=4, mcq_pro_m39=4, mcq_zh_m39=1,
              tpl_hellaswag_m39=4, tpl_winogrande_m39=4, tpl_piqa_m39=4, tpl_arc_easy_m39=4, tpl_arc_challenge_m39=4,
              tpl_openbookqa_m39=2, tpl_boolq_m39=4, tpl_sciq_m39=4, tpl_commonsense_qa_m39b=4, tpl_social_iqa_m39=4,
              tpl_copa_m39=4, race_m39b=2, squad_m39b=2, drop_m39c=2, cbqa_m39=2, boolq_m39b=1, gsm8k_m39=3,
              math_m39c=4, omr_m39j=3, omr_m39j2=3, spec_unconditionalalgorithmic_m39c=3, code_mbpp_orig_m39=4,
              aqua30_f36=4, dis36_f36=4)


def tokens(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) / 2


def main():
    steps, tps, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    total = steps * tps
    env = subprocess.run(['bash', '-c', f'. {R}/mix7b65_v10d.env; echo "$KF_DECAY_MIX"'], capture_output=True, text=True).stdout.strip()
    rep = {k: float(v) for k, v in (x.split('=') for x in env.split(',')) if k not in DROP}
    s = sum(rep.values())
    w = {k: REPLAY_SHARE * v / s for k, v in rep.items()}
    sets = sorted(os.listdir(MID))
    missing = set(PASSES) - set(sets)
    if missing:
        raise SystemExit(f'mid39 sets missing on this pod: {sorted(missing)}')
    mid = {}
    for k in sets:
        full = tokens(f'{MID}/{k}')
        mid[k] = PASSES[k] * full / 2 / total          # target = passes x one half
    mid_share = sum(mid.values())
    # replay is 75%; mid39 targets are absolute token counts; renormalise replay so that the whole mix sums to 1
    scale = (1 - mid_share) / REPLAY_SHARE
    w = {k: v * scale for k, v in w.items()}
    w.update(mid)
    reels = f'{out}/reels_mid39'
    os.makedirs(reels, exist_ok=True)
    rows, bad = [], []
    for k, v in sorted(w.items(), key=lambda x: -x[1]):
        src = f'{MID}/{k}' if k in mid else os.path.realpath(f'{REPLAY_REELS}/{k}')
        if not os.path.isdir(src) or not glob.glob(f'{src}/*.u16'):
            bad.append(f'no data for {k} ({src})'); continue
        link = f'{reels}/{k}'
        if not os.path.islink(link):
            os.symlink(src, link)
        t = tokens(src); p = v * total / t
        rows.append(dict(domain=k, share=round(v, 6), tokens_m=round(t / 1e6, 2), passes=round(p, 2), part='mid39' if k in mid else 'replay'))
        if p > CAP:
            bad.append(f'{k} would pass {p:.2f} times (> {CAP})')
    if bad:
        print('\n'.join(bad)); raise SystemExit('MIX_FAIL')
    mix = ','.join(f'{r["domain"]}={r["share"]}' for r in rows)
    open(f'{out}/mix_mid39.env', 'w').write(
        f'# mid39 mix, {steps} steps x {tps:.0f} tokens, one worker (pod M); built by runs17/mid39/mix_mid39.py\n'
        f'# mid39 share {mid_share:.4f}, replay {1 - mid_share:.4f} (decay mix v10d proportions, without {sorted(DROP)})\n'
        f'KF_MIX="{mix}"\n')
    json.dump(rows, open(f'{out}/mix_mid39_report.json', 'w'), indent=1)
    print(f'MIX_OK domains {len(rows)}  mid39 share {mid_share:.4f}  replay {1 - mid_share:.4f}')
    for r in rows:
        if r['part'] == 'mid39' or r['passes'] > 1.5:
            print(f"  {r['part']:6s} {r['domain']:36s} share {r['share']:.5f}  tokens {r['tokens_m']:8.2f}M  passes {r['passes']:.2f}")


if __name__ == '__main__':
    main()
