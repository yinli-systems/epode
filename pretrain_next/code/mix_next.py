#!/usr/bin/env python3
"""Mid-training / anneal mix of the flagship from recipe/recipe_flagship15b6.json (pretrain_next copy of mix_mid41.py).

Same algorithm as runs17/mid41/mix_mid41.py: each group gets its share, each domain inside a group gets share by weight,
a domain's passes over its available tokens are capped (phase 'cap'), and the share a capped domain cannot use goes to
the uncapped domains of the same group. Fails (MIX_FAIL) on any missing domain or unfillable group; never drops a
domain silently (mix13.py did, which could have trained a run without its chat slice).
Changes against mix_mid41.py: groups come from the recipe phase instead of the source; domains are looked up under
--roots (first match wins) and linked into OUT/reels_<phase>; banned sources (KodCode-style code, long-LaTeX maths)
are refused by name; the env file is named after the phase.

usage: mix_next.py RECIPE PHASE TOKENS_PER_STEP OUT_DIR --roots DIR[,DIR...]   (steps = tokens_b * 1e9 / TOKENS_PER_STEP)
"""
import argparse, glob, json, os

def tokens(d):
    return sum(os.path.getsize(f) for f in glob.glob(f'{d}/*.u16')) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recipe'); ap.add_argument('phase'); ap.add_argument('tokens_per_step', type=float); ap.add_argument('out')
    ap.add_argument('--roots', required=True); ap.add_argument('--tokens-b', type=float, default=0.)
    a = ap.parse_args()
    R = json.load(open(a.recipe)); P = R['phases'][a.phase]
    total = (a.tokens_b or P['tokens_b']) * 1e9; steps = int(total // a.tokens_per_step); CAP = P.get('cap', 4.0)
    roots = a.roots.split(','); bans = R['bans']['source_substrings']
    reels = f'{a.out}/reels_{a.phase}'; os.makedirs(reels, exist_ok=True)
    def src(k):
        for r in roots:
            if os.path.isdir(f'{r}/{k}') and glob.glob(f'{r}/{k}/*.u16'):
                return os.path.realpath(f'{r}/{k}')
        return ''
    rows, bad, share = [], [], {}
    for g, (gs, ws) in P['groups'].items():
        av = {}
        for k in ws:
            if any(b in k.lower() for b in bans):
                bad.append(f'banned domain {k}'); continue
            s = src(k); t = tokens(s) if s else 0
            if t < 8193 * 4: bad.append(f'no data for {k} (roots {roots})'); continue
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
            share[k] = v; l = f'{reels}/{k}'
            if not os.path.exists(l): os.symlink(src(k), l)
            rows.append(dict(domain=k, group=g, share=round(v, 6), tokens_m=round(av[k] / 1e6, 1), passes=round(v * total / av[k], 3)))
    if bad:
        print('\n'.join(bad)); raise SystemExit('MIX_FAIL')
    tot = sum(share.values())
    rows.sort(key=lambda r: -r['share'])
    mix = ','.join(f'{r["domain"]}={r["share"] / tot:.6f}' for r in rows)
    env = f'{a.out}/mix_flagship15b6_{a.phase}.env'
    open(env, 'w').write(f'# flagship15b6 {a.phase} mix, {steps} steps x {a.tokens_per_step:.0f} tokens; pretrain_next/code/mix_next.py\n'
                         f'KF_MIX="{mix}"\nKF_DECAY_MIX="{mix}"\nKF_REELS_PHASE={reels}\n')
    json.dump(dict(phase=a.phase, steps=steps, tokens=total, groups={g: round(sum(r['share'] for r in rows if r['group'] == g) / tot, 4) for g in P['groups']},
                   domains=rows), open(f'{a.out}/mix_flagship15b6_{a.phase}_report.json', 'w'), indent=1)
    print(f'MIX_OK {a.phase}: {len(rows)} domains, {total / 1e9:.1f}B tokens, {steps} steps -> {env}')
    for g in P['groups']:
        print(f'  {g:7s} {sum(r["share"] for r in rows if r["group"] == g) / tot:.4f}')


if __name__ == '__main__':
    main()
