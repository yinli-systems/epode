#!/usr/bin/env python3
"""mid41: long Dolmino-style mid-training mix for Saga 7B (plan 2026-11-20, reports/improve_plan_1120.md).

Run: from the full stable3 state at step 8,000 (LR 3.70e-4), linear decay to a tenth over D steps (~20B tokens).
Shares follow OLMo 2 Dolmino (arXiv 2501.00656: ~half filtered top web, FineWeb-Edu, FLAN, papers, wiki, StackExchange,
~17.5% maths) adjusted to our gaps (HellaSwag / ARC need general web; MMLU / MMLU-Pro need edu + reference + textbook;
GSM8K needs verified word-problem chains) and to what is decontaminated on pod M:
  web_hq 40   DCLM top tiers, Nemotron-CC-HQ, CC top, WikiHow/lifestyle (HellaSwag, PIQA)
  edu    13   FineWeb-Edu (ARC, MMLU)
  ref    10   Wikipedia, peS2o, science PDFs, StackExchange, PG19, wiki leads (MMLU, MMLU-Pro)
  book    4   Cosmopedia textbook units (college / high-school / researchers), textbook19
  math   16   tinyGSM-MIND, tulu_math, MetaMath GSM, OpenMathReasoning, MathCoder2 synth, FineMath, web maths, SwallowMath
  code    9   Crane / Swallow / Stack-Edu code, HumanEval-style functions
  qa      3   FLAN, wiki RC-QA, reading comprehension
  fmt     3.5 mid39 exam / format / benchmark-template sets 
  zh      1.5 Chinese edu / wiki (keeps the zh BPB from drifting further)
Each domain's passes over its available tokens are capped (CAP); the share a capped domain cannot use goes to the uncapped
domains of the same group. Fails on missing data or if any domain still exceeds CAP.
usage: mix_mid41.py <steps> <tokens_per_step> <out_dir>
"""
import glob, json, os, re, sys

R = '/opt/keyframe-v12-20261106'
V12R = f'{R}/runs7b/stable3cfg/reels_v12'; MID = '/opt/data39/mid39'; D41 = '/opt/data41/out'
GSMMETA = ['/opt/data19/split/w0/gsmmeta19', '/opt/data19/split/w1/gsmmeta19']
CAP = 4.0
G = {
    'web_hq': (0.40, dict(dclm16f_v7=4, dclm13_v7=3, nemohq40=3, cc_top_v7=0.5, life29=0.4, cs15_howto=0.3)),
    'edu': (0.13, dict(fwedu4_27=1, fwedu4b_28=1, fwedu13_v7=1)),
    'ref': (0.10, dict(wiki13_v7=4, pes2o16_v7=2.5, sci_pdf_v7=1.5, se16_v8=1, pg19_28=0.5, wikilead19=0.5)),
    'book': (0.04, dict(cosmo41=3.5, textbook19=0.3, medtext19=0.2)),
    'math': (0.16, dict(tgsm41=3.5, tulum41=1, metam41=0.3, gsmmeta19=0.6, omr_m39j=0.3, omr_m39j2=0.5, mc2m41=2.5,
                        finemath13_v8=2, crane_math_v7=2, swallow_math_qa_v8=1.5, msol16_r1_v8=1, infimath13_v7=0.8,
                        math_m39c=0.1, gsm8k_m39=0.1, mathshort19_plain=0.1)),
    'code': (0.09, dict(crane_code=3, swallow_code_v8=2, stack_edu_top_v8=2, code_v7=1.5, code_he=0.3, swe16_traj=0.2)),
    'qa': (0.03, dict(flan_v7=1, wiki_rcqa_v7=1.5, rc_orca27=0.3, b17_race_p1_v8=0.1, b17_race_p2_v8=0.1)),
    'fmt': (0.035, dict(dqa_nvagr_m39=3, mcq_en_m39=1, mcq_pro_m39=1, tpl_hellaswag_m39=1, tpl_piqa_m39=1,
                        tpl_winogrande_m39=1, tpl_arc_challenge_m39=1, tpl_arc_easy_m39=1, tpl_boolq_m39=1,
                        tpl_openbookqa_m39=1, tpl_sciq_m39=1, tpl_commonsense_qa_m39b=1, tpl_social_iqa_m39=1,
                        race_m39b=1, squad_m39b=1, drop_m39c=1, cbqa_m39=1, boolq_m39b=1, code_mbpp_orig_m39=1,
                        law29_f36=1, rev30_f36=1, spec_unconditionalalgorithmic_m39c=1, fc_mmlu_bal=1, sci_mmlu_bal=1,
                        mmlux23_v8=1)),
    'zh': (0.015, dict(zh_edu=2, edu_zh=1, zhwiki20=0.3)),
}


def tokens(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) / 2


def src(k, reels):
    if k == 'gsmmeta19':
        return f'{reels}/gsmmeta19'
    if os.path.isdir(f'{MID}/{k}'):
        return f'{MID}/{k}'
    if os.path.isdir(f'{D41}/w0/{k}'):
        return f'{reels}/{k}'
    return os.path.realpath(f'{V12R}/{k}')


def main():
    steps, tps, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    total = steps * tps
    reels = f'{out}/reels_mid41'; os.makedirs(reels, exist_ok=True)
    gm = f'{reels}/gsmmeta19'; os.makedirs(gm, exist_ok=True)
    for i, d in enumerate(GSMMETA):
        for f in glob.glob(f'{d}/*.u16'):
            l = f'{gm}/w{i}_{os.path.basename(f)}'
            os.path.islink(l) or os.symlink(f, l)
    for k in {k for _, (_, ws) in G.items() for k in ws}:         # data41 sets: both worker halves in one domain dir
        if os.path.isdir(f'{D41}/w0/{k}'):
            os.makedirs(f'{reels}/{k}', exist_ok=True)
            for w in (0, 1):
                for f in glob.glob(f'{D41}/w{w}/{k}/*.u16'):
                    l = f'{reels}/{k}/w{w}_{os.path.basename(f)}'
                    os.path.islink(l) or os.symlink(f, l)
    rows, bad, share = [], [], {}
    for g, (gs, ws) in G.items():
        av = {}
        for k in ws:
            s = src(k, reels)
            t = tokens(s) if os.path.isdir(s) else 0
            if t < 8193: bad.append(f'no data for {k} ({s})'); continue
            av[k] = t
        w = {k: ws[k] for k in av}; fixed = {}
        for _ in range(50):                                          # cap passes, give the rest to the others
            free = {k: v for k, v in w.items() if k not in fixed}
            left = gs - sum(fixed.values())
            if not free or left <= 0: break
            s = sum(free.values()); ch = False
            for k, v in free.items():
                if left * v / s * total > CAP * av[k]:
                    fixed[k] = CAP * av[k] / total; ch = True
            if not ch:
                for k, v in free.items(): fixed[k] = left * v / s
                break
        if sum(fixed.values()) < gs * 0.98: bad.append(f'group {g} can only fill {sum(fixed.values()):.4f} of {gs}')
        for k, v in fixed.items():
            share[k] = v; s = src(k, reels)
            l = f'{reels}/{k}'
            if not os.path.exists(l): os.symlink(s, l)
            rows.append(dict(domain=k, group=g, share=round(v, 6), tokens_m=round(av[k] / 1e6, 1), passes=round(v * total / av[k], 3)))
    tot = sum(share.values())
    if bad:
        print('\n'.join(bad)); raise SystemExit('MIX_FAIL')
    rows.sort(key=lambda r: -r['share'])
    mix = ','.join(f'{r["domain"]}={r["share"] / tot:.6f}' for r in rows)
    open(f'{out}/mix_mid41.env', 'w').write(f'# mid41 mix, {steps} steps x {tps:.0f} tokens, pod M; runs17/mid41/mix_mid41.py\nKF_MIX="{mix}"\nKF_DECAY_MIX="{mix}"\n')
    json.dump(dict(steps=steps, tokens=total, groups={g: round(sum(r['share'] for r in rows if r['group'] == g) / tot, 4) for g in G}, domains=rows),
              open(f'{out}/mix_mid41_report.json', 'w'), indent=1)
    print(f'MIX_OK {len(rows)} domains, sum {tot:.4f}, {total / 1e9:.1f}B tokens')
    for g in G:
        print(f'  {g:7s} {sum(r["share"] for r in rows if r["group"] == g) / tot:.4f}')
    for r in rows[:60]:
        print(f"  {r['group']:6s} {r['domain']:34s} {r['share'] / tot:.5f}  {r['tokens_m']:9.1f}M  passes {r['passes']:.2f}")


if __name__ == '__main__':
    main()
