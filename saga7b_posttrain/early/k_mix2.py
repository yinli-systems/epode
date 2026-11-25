"""K stage v2 mix (2026-11-25: continued training for knowledge breadth (MMLU), advanced math, code, language understanding;
very high data quality). Our domains come from reels_q (build_reels_q.py: original builder + strict quality / repetition gate) as
q_<name>; the base's own mid41 domains are replayed from their intact files, with explicit extra shares for mid41's code and
math domains. Builds /opt/saga_loop/reels_kmix2 (symlinks only) and writes code/k_mix2.txt. Domains are capped at MAX_EP epochs
and the freed share is redistributed. usage: k_mix2.py [steps]"""
import json, os, sys
STEPS, ROWS, SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 6000, 256, 4096
TOTAL = STEPS * ROWS * (SEQ + 1); MAX_EP = 3.0
L = '/opt/saga_loop'; RQ = f'{L}/reels_q'; R41 = '/opt/keyframe-v12-20261106/runs7b/mid41cfg/reels_mid41'; OUT = f'{L}/reels_kmix2'
REPLAY = 0.20      # plus the code / math boosts below, also mid41 domains: ~38% of the run follows x24q's own data
OURS = dict(  # English knowledge breadth
            wiki_en=.13, know_hq=.09, fineweb_edu=.06, nemo_hq_med=.03, cos_textbooks=.04, knowhq=.02, stackexchange=.04,
            cos_web=.01, cos_wikihow=.01, cos_stories=.005,
            # advanced math
            finemath=.07, numina_text=.04, dolmino_math=.025, cos_math=.015,
            # language understanding / logic / QA formats (training splits only)
            flan=.03, qa_train=.015, logic_text=.008,
            # Chinese
            zh_edu=.15, wiki_zh=.115, zhihu=.04, coig=.015,
            # books
            pg19=.008,
            # other languages: tier 2 ~1% each, tier 3 ~0.3% each
            **{f'fw2_{x}': .0105 for x in ('jpn', 'kor', 'deu', 'fra', 'spa', 'rus', 'por', 'ita')},
            **{f'fw2_{x}': .0032 for x in ('hin', 'tha', 'tur', 'vie', 'ind')})
BOOST = dict(swallow_code_v8=.04, stack_edu_top_v8=.04, code_v7=.02,                       # code ~10%
             crane_math_v7=.015, swallow_math_qa_v8=.025, infimath13_v7=.02, finemath13_v8=.02)  # math +8% (advanced math)


def intact(root, name):
    d = f'{root}/{name}'
    if not os.path.isdir(d): return []
    return [os.path.realpath(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.u16') and os.path.exists(f'{d}/{f}')]


def dom_tokens(root, name):
    return sum(os.path.getsize(f) // 2 for f in intact(root, name))


env = open('/opt/keyframe-v12-20261106/runs7b/mid41cfg/mix_mid41.env').read()
spec = env.split('KF_MIX=', 1)[1].split('\n', 1)[0].strip().strip('"\'')
mix41 = {k.strip(): float(v) for k, v in (x.rsplit('=', 1) for x in spec.split(','))}
s41 = sum(mix41.values()); ours_sum = sum(OURS.values()); boost_sum = sum(BOOST.values())
# short-QA training splits (ARC / OBQA / CSQA / ... train, FLAN) are short by nature: the min-length rule of build_reels_q.py
# removed 88% of qa_train, so these two come from reels_k (same 13-gram decontamination and exact dedup, no length rule)
FROM_RK = {'qa_train', 'flan'}
plan = {f'q_{k}': [v / ours_sum * (1 - REPLAY - boost_sum), f'{L}/reels_k' if k in FROM_RK else RQ, k] for k, v in OURS.items()}
for k, v in mix41.items():
    plan[k] = [v / s41 * REPLAY + BOOST.get(k, 0.), R41, k]
toks = {n: dom_tokens(r, d) for n, (_, r, d) in plan.items()}
gone = [n for n in plan if toks[n] < 10 * (SEQ + 1)]
print('SKIPPED (no data):', gone)
for n in gone: del plan[n]
s = sum(p[0] for p in plan.values())
for n in plan: plan[n][0] /= s
for _ in range(10):
    over = {n for n, (sh, _, _) in plan.items() if sh * TOTAL / max(1, toks[n]) > MAX_EP}
    if not over: break
    freed = 0.
    for n in over:
        cap = MAX_EP * toks[n] / TOTAL; freed += plan[n][0] - cap; plan[n][0] = cap
    rest = sum(plan[n][0] for n in plan if n not in over)
    for n in plan:
        if n not in over: plan[n][0] += freed * plan[n][0] / rest
os.makedirs(OUT, exist_ok=True)
for n, (_, r, d) in plan.items():
    link = f'{OUT}/{n}'
    if r in (RQ, f'{L}/reels_k'):
        if not os.path.islink(link): os.symlink(f'{r}/{d}', link)
    else:
        os.makedirs(link, exist_ok=True)
        for i, f in enumerate(intact(r, d)):
            t = f'{link}/{i:05d}_{os.path.basename(f)}'
            if not os.path.lexists(t): os.symlink(f, t)
mix = ','.join(f'{n}={plan[n][0]:.6f}' for n in sorted(plan, key=lambda n: -plan[n][0]) if plan[n][0] > 0)
open(f'{L}/code/k_mix2.txt', 'w').write(mix + '\n')
grp = lambda keys: sum(plan[n][0] for n in plan if any(n == k or n == 'q_' + k for k in keys))
print(f'TOTAL {TOTAL/1e9:.2f}B tokens over {STEPS} steps')
print('shares: replay+boost %.3f | chinese %.3f | math %.3f | code %.3f' % (
    sum(plan[n][0] for n in plan if not n.startswith('q_')), grp(['zh_edu', 'wiki_zh', 'zhihu', 'coig', 'edu_zh', 'zhwiki20']),
    grp(['finemath', 'numina_text', 'dolmino_math', 'cos_math', 'crane_math_v7', 'swallow_math_qa_v8', 'infimath13_v7', 'finemath13_v8', 'tgsm41']),
    grp(['swallow_code_v8', 'stack_edu_top_v8', 'code_v7', 'stackexchange'])))
for n in sorted(plan, key=lambda n: -plan[n][0])[:30]:
    sh = plan[n][0]; print(f'  {n:24s} share {100*sh:5.2f}%  tokens {toks[n]/1e6:9.1f}M  epochs {sh*TOTAL/max(1,toks[n]):.2f}')
print('MIX2_WRITTEN', len(plan), 'domains')
