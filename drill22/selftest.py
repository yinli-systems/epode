"""Self-test of every family: N items each through every layout; options distinct; ten-option keys uniform."""
import random, collections, sys, importlib
sys.path.insert(0, '.')
import core
for m in sys.argv[2:]: importlib.import_module(m)
N = int(sys.argv[1]); rng = random.Random(1); bad = collections.Counter(); keys = collections.Counter()
for name, (area, split, fn) in core.FAMS.items():
    for i in range(N):
        it = core.check(fn(rng))
        assert core.render(it, 'mcall', rng), it
        for lay in ('native', 'cot', 'qa', 'mc4', 'mc5', 'mc10'):
            r = core.render(it, lay, rng)
            if r is None:
                if lay in ('qa',) or (lay == 'cot' and it['steps']) or (lay == 'native' and it['kind'] == 'num' and it['steps']) or (lay.startswith('mc') and len(it['wrong']) >= int(lay[2:]) - 1): bad[name, lay] += 1
                continue
            if lay == 'mc10': keys[r[-1]] += 1
            if lay.startswith('mc'):
                opts = [l[3:] for l in r.split('\n')[-1 - int(lay[2:]):-1]]; assert len(set(opts)) == len(opts), r
sp = collections.Counter((a, s) for a, s, _ in core.FAMS.values())
print('families', dict(sp), 'layout failures', dict(bad)); print('mc10 keys', sorted(keys.items()))
