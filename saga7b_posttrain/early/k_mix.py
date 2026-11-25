"""K-stage mix for the fast trainer (2026-11-25). Builds /opt/saga_loop/reels_kmix (symlinks only) with our new domains as k_<name>
(from reels_k) and the base's own mid41 domains (replay, x24q's training mix), and writes the KF mix string.
Targets are shares of the whole run; replay keeps mid41's internal proportions. Any domain that would exceed MAX_EP epochs is cut
to MAX_EP and the freed share goes back to the others pro rata. Prints the plan (share, tokens, epochs) per domain."""
import json, os, sys
STEPS, ROWS, SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 4300, 256, 4096
TOTAL = STEPS * ROWS * (SEQ + 1)
MAX_EP = 3.0
L = '/opt/saga_loop'; RK = f'{L}/reels_k'; R41 = '/opt/keyframe-v12-20261106/runs7b/mid41cfg/reels_mid41'; OUT = f'{L}/reels_kmix'
REPLAY = 0.25
OURS = dict(finemath=.09, numina_text=.04, dolmino_math=.03, cos_math=.015,
            kodcode_text=.02, stackexchange=.05,
            wiki_en=.08, fineweb_edu=.05, nemo_hq_med=.03, knowhq=.03, cos_textbooks=.04, cos_web=.015, cos_wikihow=.005,
            zh_edu=.05, wiki_zh=.04, zhihu=.015, coig=.005,
            flan=.03, qa_train=.02, logic_text=.01, pg19=.01, cos_stories=.005,
            **{f'fw2_{x}': .003 for x in ('spa', 'fra', 'deu', 'por', 'ita', 'ind', 'rus', 'vie', 'jpn', 'kor')})


def intact(root, name):
    """Real .u16 files of a domain (mid41's reels hold symlinks into data dirs that were deleted earlier; those are skipped)."""
    d = f'{root}/{name}'
    if not os.path.isdir(d): return []
    return [os.path.realpath(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.u16') and os.path.exists(f'{d}/{f}')]


def dom_tokens(root, name):
    return sum(os.path.getsize(f) // 2 for f in intact(root, name))


mix41 = {}
env = open('/opt/keyframe-v12-20261106/runs7b/mid41cfg/mix_mid41.env').read()
spec = env.split('KF_MIX=', 1)[1].split('\n', 1)[0].strip().strip('"\'')
for item in spec.split(','):
    k, v = item.rsplit('=', 1); mix41[k.strip()] = float(v)
s41 = sum(mix41.values())
plan = {}   # name -> (share, root, domain)
ours_sum = sum(OURS.values())
for k, v in OURS.items():
    plan[f'k_{k}'] = [v / ours_sum * (1 - REPLAY), RK, k]
for k, v in mix41.items():
    plan[k] = [v / s41 * REPLAY, R41, k]
toks = {n: dom_tokens(r, d) for n, (_, r, d) in plan.items()}
gone = [n for n in plan if toks[n] < 10 * (SEQ + 1)]
print('SKIPPED (no intact data):', gone)
for n in gone: del plan[n]
s = sum(p[0] for p in plan.values())
for n in plan: plan[n][0] /= s            # renormalise after dropping the missing replay domains
for _ in range(10):            # cap epochs, redistribute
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
    if r == RK:                           # our reels: whole directory
        if not os.path.islink(link): os.symlink(f'{r}/{d}', link)
    else:                                 # replay: a real directory linking only the intact files
        os.makedirs(link, exist_ok=True)
        for i, f in enumerate(intact(r, d)):
            t = f'{link}/{i:05d}_{os.path.basename(f)}'
            if not os.path.lexists(t): os.symlink(f, t)
mix = ','.join(f'{n}={plan[n][0]:.6f}' for n in sorted(plan, key=lambda n: -plan[n][0]) if plan[n][0] > 0)
open(f'{L}/code/k_mix.txt', 'w').write(mix + '\n')
rep = sum(plan[n][0] for n in plan if not n.startswith('k_'))
zh = sum(plan[n][0] for n in ('k_zh_edu', 'k_wiki_zh', 'k_zhihu', 'k_coig', 'zh_edu', 'edu_zh', 'zhwiki20') if n in plan)
print(f'TOTAL tokens {TOTAL/1e9:.2f}B over {STEPS} steps; replay share {rep:.3f}; chinese share {zh:.3f}')
for n in sorted(plan, key=lambda n: -plan[n][0])[:40]:
    sh = plan[n][0]; print(f'  {n:28s} share {100*sh:5.2f}%  tokens {toks[n]/1e6:8.1f}M  epochs {sh*TOTAL/max(1,toks[n]):.2f}')
print('MIX_WRITTEN', len(plan), 'domains')
