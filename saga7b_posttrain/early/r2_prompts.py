"""Build the round-2 prompt set: pool multi/rlvr (with IFEval ground truth), truncated mt_v4 multi-turn contexts (en/zh),
lc-style follow-ups excluded. Writes prompts.jsonl {id, kind, lang, messages, gt?}. usage: r2_prompts.py OUT N_SCALE"""
import json, random, ast, sys
OUT = sys.argv[1]; S = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
R = random.Random(11)
def ms(x): return ast.literal_eval(x) if isinstance(x, str) else x
def zh(s): return sum('一' <= ch <= '鿿' for ch in s) > 0.2 * max(1, len(s))
pool = [json.loads(l) for l in open('/workspace/saga_dpo_1122/pool.clean.jsonl')]
evalq = set()
for f in ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat', 'rewrite']:
    for l in open(f'/opt/chat17/evalsets/{f}.jsonl'):
        for u in json.loads(l)['users']: evalq.add(u.strip()[:80])
out = []
multi = [r for r in pool if r['src'] == 'multi']; R.shuffle(multi)
for r in multi[:int(3000 * S)]:
    m = ms(r['messages']); m = [x for x in m if x['role'] != 'system']
    while m and m[-1]['role'] != 'user': m = m[:-1]
    if not m or m[-1]['content'].strip()[:80] in evalq: continue
    out.append(dict(id=r['id'], kind='multi', lang='zh' if zh(m[-1]['content']) else 'en', messages=m))
rl = [r for r in pool if r['src'] == 'rlvr']; R.shuffle(rl)
for r in rl[:int(1500 * S)]:
    out.append(dict(id=r['id'], kind='rlvr', lang='en', messages=[{'role': 'user', 'content': r['user']}], gt=ms(r['gt'])))
mt = [json.loads(l) for l in open('/workspace/saga_deep_runs/mt_v4.clean.jsonl')]; R.shuffle(mt)
for r in mt[:int(2500 * S)]:
    m = ms(r['messages']); ui = [i for i, x in enumerate(m) if x['role'] == 'user' and i > 0]
    if not ui: continue
    k = R.choice(ui); ctx = m[:k + 1]
    out.append(dict(id=r['id'] + f'-t{k}', kind='mt', lang=r.get('lang', 'en'), messages=ctx))
R.shuffle(out)
with open(OUT, 'w') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
import collections; print('PROMPTS', len(out), collections.Counter((r['kind'], r['lang']) for r in out))
