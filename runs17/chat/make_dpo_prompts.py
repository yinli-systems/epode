"""Prompt set for on-policy DPO (about 20k rows): prompts the SFT data did not use (rows past the teacher caps of the
WildChat / Magpie / COIG-CQIA / KodCode pools), multi-turn prefixes of verified emotional-support and video-rewrite
conversations (cut before a random later user turn, so preferences cover replies deep in a conversation), and maths
problems with references (verifier decides). Decontaminated afterwards with decon_chat.py.
usage: make_dpo_prompts.py GEN_NAME OUT.jsonl"""
import json, random, sys
P = '/opt/chat17/data/prompts'; G = f'/opt/chat17/data/gen/{sys.argv[1]}/verified.jsonl'; out = sys.argv[2]
rng = random.Random(4242); rows = []
def take(pool, start, n):
    for i, l in enumerate(open(f'{P}/{pool}.jsonl')):
        if i < start: continue
        if i >= start + n: break
        r = json.loads(l); r['messages'] = r['messages'][:1]
        if r['messages']: rows.append(dict(r, dpo_src=pool))
take('wc_en', 24000, 5000); take('wc_zh', 14000, 3000); take('mg_zh', 10000, 1500); take('cq_zh', 8000, 1500); take('code_t', 24000, 3000)
emp, rw, math = [], [], []
for l in open(G):
    r = json.loads(l); s = r['src']
    if s in ('esconv', 'cpsycound', 'persona_en', 'persona_zh'): emp.append(r)
    elif s.startswith('persona_rw'): rw.append(r)
    elif r.get('task') in ('gsm', 'math'): math.append(r)
for pool, src, n in ((emp, 'emp', 4000), (rw, 'rw', 1000)):
    rng.shuffle(pool)
    for r in pool[:n]:
        users = [i for i, m in enumerate(r['messages']) if m['role'] == 'user']
        k = rng.choice(users)                                   # cut before the reply to this user turn
        rows.append(dict(r, messages=r['messages'][:k + 1], dpo_src=src))
rng.shuffle(math)
for r in math[:3000]: rows.append(dict(r, messages=r['messages'][:1], dpo_src='math'))
rng.shuffle(rows)
with open(out, 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
import collections; print('DPO_PROMPTS', len(rows), dict(collections.Counter(r['dpo_src'] for r in rows)))
