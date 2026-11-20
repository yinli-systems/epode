#!/usr/bin/env python3
"""mid40 mid-training mix for Saga 7B on pod M (proposal, 2026-11-20), start model xa11 (mxs 1/2 + anneal mean an11 1/2).

Why: after the stable3 anneal every model lost ~8 GSM8K points to mxs; 193 of the 196 lost items are wrong numbers (not
format), with shorter chains (median 296 vs 348 chars) that skip restating the problem. In mix v12 grade-school
word-problem solutions were ~0.07% of the tokens. Decoded samples (/opt/t18/mathstyle.py, 2026-11-20):
  gsmmeta19   MetaMathQA GSM rephrasings, answer = train answer (data19_plan.md), decon 0: Q:/A: format of the 8-shot
              prompt, 100% explanatory ("Let's assume ... Therefore ... The answer is"), 28M tokens (both halves)
  omr_m39j/j2 OpenMathReasoning write-ups, 94-96% explanatory, numbered steps
  gsm8k_m39   GSM8K train with <<calc>> annotations (46%), math_m39c MATH-style terse solutions (median 490 chars)
Changes against mid39 (PASSES are per worker half, as in mix_mid39.py; both halves are on M):
  gsmmeta19 new at 2 passes over both halves (56M tokens), omr_m39j / omr_m39j2 3 -> 4, gsm8k_m39 3 -> 2, math_m39c 4 -> 2.
Replay: mix v12 shares (the stable3 mix: Nemotron-HQ, FineWeb-Edu, DCLM, code, maths web, wiki, papers) without the sets
that the mid part carries. Fails if any domain would pass more than CAP times.
usage: mix_mid40.py <steps> <tokens_per_step> <out_dir>
"""
import glob, json, os, re, sys

R = '/opt/keyframe-v12-20261106'; MID = '/opt/data39/mid39'
V12 = f'{R}/runs7b/stable3cfg/mix7b65_v12.env'; V12R = f'{R}/runs7b/stable3cfg/reels_v12'
GSMMETA = ['/opt/data19/split/w0/gsmmeta19', '/opt/data19/split/w1/gsmmeta19']
CAP = 4.0
PASSES = dict(dqa_nvagr_m39=2, law29_f36=1, rev30_f36=2, mcq_en_m39=4, mcq_pro_m39=4, mcq_zh_m39=1,
              tpl_hellaswag_m39=4, tpl_winogrande_m39=4, tpl_piqa_m39=4, tpl_arc_easy_m39=4, tpl_arc_challenge_m39=4,
              tpl_openbookqa_m39=2, tpl_boolq_m39=4, tpl_sciq_m39=4, tpl_commonsense_qa_m39b=4, tpl_social_iqa_m39=4,
              tpl_copa_m39=4, race_m39b=2, squad_m39b=2, drop_m39c=2, cbqa_m39=2, boolq_m39b=1, gsm8k_m39=2,
              math_m39c=2, omr_m39j=4, omr_m39j2=4, spec_unconditionalalgorithmic_m39c=3, code_mbpp_orig_m39=4,
              aqua30_f36=4, dis36_f36=4)
GSMMETA_PASSES_BOTH = 2.0


def tokens(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) / 2


def main():
    steps, tps, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    total = steps * tps
    v12 = {a: float(b) for a, b in (x.split('=') for x in re.search(r'^KF_MIX="([^"]+)"', open(V12).read(), re.M).group(1).split(','))}
    sets = sorted(os.listdir(MID))
    missing = set(PASSES) - set(sets)
    if missing:
        raise SystemExit(f'mid39 sets missing: {sorted(missing)}')
    reels = f'{out}/reels_mid40'; os.makedirs(reels, exist_ok=True)
    gm = f'{reels}/gsmmeta19'; os.makedirs(gm, exist_ok=True)      # both worker halves in one domain directory
    for i, d in enumerate(GSMMETA):
        for f in glob.glob(f'{d}/*.u16'):
            l = f'{gm}/w{i}_{os.path.basename(f)}'
            if not os.path.islink(l):
                os.symlink(f, l)
    mid = {k: PASSES[k] * tokens(f'{MID}/{k}') / 2 / total for k in sets if k in PASSES}
    mid['gsmmeta19'] = GSMMETA_PASSES_BOTH * tokens(gm) / total
    ms = sum(mid.values())
    rep = {k: v for k, v in v12.items() if k not in mid and k not in sets}
    s = sum(rep.values())
    w = {k: v / s * (1 - ms) for k, v in rep.items()}
    w.update(mid)
    rows, bad = [], []
    for k, v in sorted(w.items(), key=lambda x: -x[1]):
        src = gm if k == 'gsmmeta19' else f'{MID}/{k}' if k in mid else os.path.realpath(f'{V12R}/{k}')
        if not glob.glob(f'{src}/*.u16'):
            bad.append(f'no data for {k} ({src})'); continue
        if k != 'gsmmeta19':
            l = f'{reels}/{k}'
            if not os.path.islink(l):
                os.symlink(src, l)
        t = tokens(src); p = v * total / t
        rows.append(dict(domain=k, part='mid' if k in mid else 'replay', share=round(v, 6), tokens_m=round(t / 1e6, 2), passes=round(p, 3)))
        if p > CAP:
            bad.append(f'{k} would pass {p:.2f} times (> {CAP})')
    if bad:
        print('\n'.join(bad)); raise SystemExit('MIX_FAIL')
    mix = ','.join(f'{r["domain"]}={r["share"]}' for r in rows)
    open(f'{out}/mix_mid40.env', 'w').write(
        f'# mid40 mix, {steps} steps x {tps:.0f} tokens, pod M; built by runs17/mid40/mix_mid40.py\n'
        f'# mid share {ms:.4f} (mid39 sets + gsmmeta19), replay {1 - ms:.4f} (mix v12 shares)\nKF_MIX="{mix}"\n')
    json.dump(dict(steps=steps, mid_share=round(ms, 5), domains=rows), open(f'{out}/mix_mid40_report.json', 'w'), indent=1)
    g = lambda pat: sum(r['share'] for r in rows if re.search(pat, r['domain']))
    print(f'MIX_OK domains {len(rows)}  mid {ms:.4f}  replay {1 - ms:.4f}')
    print(f'  word-problem CoT (gsmmeta19, gsm8k_m39, omr_m39j/j2, b17*gsm8k*) {g("gsmmeta|gsm8k|omr_m39"):.4f}'
          f'  format templates (tpl_*) {g("^tpl_"):.4f}  MCQ (mcq_*) {g("^mcq_"):.4f}  nemohq40 {g("^nemohq"):.4f}')
    for r in rows:
        if r['part'] == 'mid' or r['share'] > 0.03:
            print(f"  {r['part']:6s} {r['domain']:36s} share {r['share']:.5f}  tokens {r['tokens_m']:9.2f}M  passes {r['passes']:.2f}")


if __name__ == '__main__':
    main()
