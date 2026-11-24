"""ChatQA2 long SFT -> chat jsonl. NarrativeQA_131072: group QAs by book into multi-turn (<=6 Qs). long_sft: single turn."""
import json, re, random, collections
R = random.Random(2); D = '/opt/saga_loop/dl/long/nvidia__ChatQA2-Long-SFT-data'
TOK = re.compile(r'<\|[a-z_]+\|>')
def cl(s): return TOK.sub('', s or '').replace('ï»¿', '').replace('﻿', '').strip()
n1 = n2 = 0
with open('/opt/saga_loop/data/big/chatqa2_long.jsonl', 'w') as g:
    d = json.load(open(f'{D}/NarrativeQA_131072/NarrativeQA_131072_QA_train.json'))
    by = collections.defaultdict(list)
    for r in d: by[r['paragraph_id']].append(r)
    del d
    for pid, rs in by.items():
        ctx = cl(rs[0]['sub-paragraphs'])[:520000]; R.shuffle(rs); msgs = []
        for i, r in enumerate(rs[:6]):
            a = r['answer'][0] if isinstance(r['answer'], list) else r['answer']
            q = cl(r['question'])
            msgs += [{'role': 'user', 'content': (f"Read the following story and answer the questions.\n\n{ctx}\n\n" if i == 0 else '') + q}, {'role': 'assistant', 'content': cl(a).rstrip('.') + '.'}]
        g.write(json.dumps(dict(src='chatqa2_nqa128k', messages=msgs), ensure_ascii=False) + '\n'); n1 += 1
    del by
    d = json.load(open(f'{D}/long_sft/long_sft_QA_train.json'))
    for r in d:
        q = cl(r['question']); ctx = cl(r.get('sub-paragraphs', ''))
        q = re.sub(r'^\s*User:\s*', '', q); q = re.sub(r'\s*Assistant:\s*$', '', q)
        a = r['answer'][0] if isinstance(r['answer'], list) else r['answer']
        if not a: continue
        g.write(json.dumps(dict(src='chatqa2_longsft', messages=[{'role': 'user', 'content': (ctx + '\n\n' if ctx else '') + q}, {'role': 'assistant', 'content': cl(a)}]), ensure_ascii=False) + '\n'); n2 += 1
print('CHATQA2', n1, n2, flush=True)
