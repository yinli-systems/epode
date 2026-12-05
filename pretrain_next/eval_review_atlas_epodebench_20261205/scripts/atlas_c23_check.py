"""Replay Atlas C23 (multi-turn preference updates) independently and audit the 'conditional update' turns.
Usage: python3 -I atlas_c23_check.py FULL.jsonl
"""
import collections
import json
import sys

recs = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
c23 = [r for r in recs if r['category_id'] == 'C23']
ops = collections.Counter()
mism = []
cond_total = cond_noop = cond_first_req_differs = 0
soft_line_no_soft = 0
feas_sizes = collections.Counter()
examples = []
for r in c23:
    pw = r['private_world_state']
    hard = {}
    excluded = set()
    soft = None
    first_req_feature = None
    for e in pw['events']:
        op = e['op']
        ops[op] += 1
        if op == 'hard_update' and ('Conditional update' in e['text']['en']):
            cond_total += 1
            f = str(e['feature'])
            before = hard.get(f)
            if before == e['value']:
                cond_noop += 1
                if len(examples) < 3:
                    examples.append(r['id'])
            if first_req_feature is not None and str(first_req_feature) != f:
                cond_first_req_differs += 1
            hard[f] = e['value']
        elif op == 'hard_update':
            if first_req_feature is None:
                first_req_feature = e['feature']
            if e['value'] is None:
                hard.pop(str(e['feature']), None)
            else:
                hard[str(e['feature'])] = e['value']
        elif op in ('remove', 'remove_requirement', 'hard_remove'):
            hard.pop(str(e['feature']), None)
        elif op in ('conditional', 'conditional_update', 'condition'):
            cond_total += 1
            f = str(e.get('feature', 0))
            before = hard.get(f)
            hard[f] = e['value']
            if before == e['value']:
                cond_noop += 1
                if len(examples) < 3:
                    examples.append(r['id'])
            if first_req_feature is not None and str(first_req_feature) != f:
                cond_first_req_differs += 1
        elif op == 'exclude':
            excluded.add(e.get('option') or e.get('id'))
        elif op == 'include':
            excluded.discard(e.get('option') or e.get('id'))
        elif op in ('soft', 'soft_preference'):
            soft = (e.get('feature'), e.get('value'))
        elif op in ('noop', 'proposal', 'retract_proposal'):
            pass
        else:
            ops['UNHANDLED:' + op] += 1
    exp = {str(k): v for k, v in (pw.get('expected_hard') or {}).items()}
    if hard != exp:
        mism.append((r['id'], hard, exp))
    feas = [o['id'] for o in pw['options'] if o['id'] not in excluded and all(o['features'][k] == v for k, v in hard.items())]
    if sorted(feas) != sorted(pw.get('feasible_options') or []):
        mism.append((r['id'], 'feasible', feas, pw.get('feasible_options')))
    feas_sizes[len(pw.get('feasible_options') or [])] += 1
    last = [m['content'] for m in r['messages'] if m['role'] == 'user'][-1]
    if ('soft preference' in last or '软偏好' in last) and pw.get('expected_soft') is None:
        soft_line_no_soft += 1
print('ops', dict(ops))
print('mismatches', len(mism), mism[:5])
print('conditional updates:', cond_total, 'no-op (requirement already had that value):', cond_noop,
      '| first stated requirement is NOT feature 0:', cond_first_req_differs, 'examples', examples)
print('final prompt mentions a soft preference but none was stated:', soft_line_no_soft, '/', len(c23))
print('feasible-set sizes', sorted(feas_sizes.items()))
