"""Independent re-solve of Atlas C04 (quantifiers/negation) formal worlds + triviality analysis.
Usage: python3 -I atlas_c04_check.py FULL.jsonl
For each record with private_world_state.constraints/query: enumerate all worlds over (P,Q) x entities,
recompute classification, and test whether the query is already decided by a single constraint
(i.e. the claim is restated or immediately implied by one sentence of the prompt).
"""
import collections
import itertools
import json
import sys

recs = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
ops = collections.Counter()


def ev(f, w):
    op = f[0]
    ops[op] += 1
    if op == 'atom':
        return w[f[1]][f[2]]
    if op == 'not':
        return not ev(f[1], w)
    if op == 'and':
        return all(ev(x, w) for x in f[1:])
    if op == 'or':
        return any(ev(x, w) for x in f[1:])
    if op == 'implies':
        return (not ev(f[1], w)) or ev(f[2], w)
    if op == 'iff':
        return ev(f[1], w) == ev(f[2], w)
    if op == 'count':
        c = sum(w[f[1]])
        return {'eq': c == f[3], 'le': c <= f[3], 'ge': c >= f[3], 'lt': c < f[3], 'gt': c > f[3]}[f[2]]
    if op == 'intersection_count':
        c = sum(1 for a, b in zip(w[f[1]], w[f[2]]) if a and b)
        return {'eq': c == f[4], 'le': c <= f[4], 'ge': c >= f[4], 'lt': c < f[4], 'gt': c > f[4]}[f[3]]
    raise KeyError(op)


unknown = collections.Counter()
mism = []
triv_single = collections.Counter()
tot = collections.Counter()
by_cls = collections.Counter()
for r in recs:
    pw = r.get('private_world_state') or {}
    if 'constraints' not in pw or 'query' not in pw:
        continue
    n = pw['universe_size']
    preds = list(pw['predicates'])
    worlds = []
    for bits in itertools.product([False, True], repeat=n * len(preds)):
        worlds.append({p: list(bits[i * n:(i + 1) * n]) for i, p in enumerate(preds)})
    try:
        sat = [w for w in worlds if all(ev(c, w) for c in pw['constraints'])]
        qv = [ev(pw['query'], w) for w in sat]
    except KeyError as e:
        unknown[str(e)] += 1
        continue
    if not sat:
        mine = 'inconsistent'
    elif all(qv):
        mine = 'entailed'
    elif not any(qv):
        mine = 'contradicted'
    else:
        mine = 'underdetermined'
    sol = (pw.get('solution') or {})
    k = (r['category_id'], r['mechanism'])
    tot[k] += 1
    by_cls[(r['difficulty'], mine)] += 1
    if mine != sol.get('classification') or len(sat) != sol.get('satisfying_worlds'):
        mism.append((r['id'], mine, sol.get('classification'), len(sat), sol.get('satisfying_worlds')))
    # single-constraint triviality: some single constraint alone already decides the query the same way
    for c in pw['constraints']:
        s1 = [w for w in worlds if ev(c, w)]
        q1 = [ev(pw['query'], w) for w in s1]
        if s1 and ((mine == 'entailed' and all(q1)) or (mine == 'contradicted' and not any(q1))):
            triv_single[k] += 1
            break
print('ops', dict(ops))
print('unsupported ops', dict(unknown))
print('classification mismatches vs stored:', len(mism), mism[:10])
print('by difficulty/class', sorted(by_cls.items()))
print('decided by ONE constraint alone (claim restated/immediate):')
for k in sorted(tot):
    print(' ', k, f'{triv_single[k]}/{tot[k]}')
print('total trivial', sum(triv_single.values()), '/', sum(tot.values()))
