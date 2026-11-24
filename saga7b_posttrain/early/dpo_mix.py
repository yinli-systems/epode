"""DPO pair mix: all on-policy r2 pairs + up to N_OLD pairs_v2 (anti-loop / cross-turn / fact kinds favoured). usage: dpo_mix.py OUT N_OLD"""
import json, ast, random, sys
OUT, NOLD = sys.argv[1], int(sys.argv[2]); R = random.Random(4)
ms = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
new = [json.loads(l) for l in open('/opt/saga_loop/data/r2/pairs.jsonl')]
old = [json.loads(l) for l in open('/workspace/saga_deep_runs/pairs_v2.jsonl')]
pri = [p for p in old if any(k in str(p.get('kind')) for k in ('loop', 'crossturn', 'sent_repeat', 'fact', 'hollow'))]
rest = [p for p in old if p not in pri] if False else [p for p in old if not any(k in str(p.get('kind')) for k in ('loop', 'crossturn', 'sent_repeat', 'fact', 'hollow'))]
R.shuffle(pri); R.shuffle(rest); old = (pri + rest)[:NOLD]
out = []
for p in new + old:
    m = ms(p['messages']); m = [x for x in m if x.get('role') in ('system', 'user', 'assistant')]
    if not m or m[-1]['role'] != 'user' or not p.get('chosen') or not p.get('rejected') or p['chosen'].strip() == p['rejected'].strip(): continue
    out.append(dict(id=p.get('id'), kind=p.get('kind'), messages=m, chosen=p['chosen'], rejected=p['rejected']))
R.shuffle(out)
with open(OUT, 'w') as f:
    for p in out: f.write(json.dumps(p, ensure_ascii=False) + '\n')
import collections; print('DPO_MIX', len(out), collections.Counter(str(p['kind']).split('_')[0] for p in out).most_common(8))
