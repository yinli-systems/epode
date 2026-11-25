"""Language-logic / reading / NLI pretraining text for the K2 anneal (train splits only; eval questions excluded) -> data/k3/logic_text.jsonl; src_k3b.json"""
import json, glob, random, sys, collections
sys.path.insert(0, '/opt/saga_loop/code')
import pandas as pd, semdata
R = random.Random(11); O = '/opt/saga_loop/data/k3'
EVALQ = set(json.loads(l)['q'] for l in open('/opt/saga_loop/eval/semset.jsonl'))
items = [it for it in semdata.load('train', R) if it['q'] not in EVALQ]
L = 'ABCDEFGH'
def render(it):
    zh = it['lang'] == 'zh'
    if it['kind'] == 'mc': a = f"{it['gold']}. {it['opts'][L.index(it['gold'])]}"
    else: a = it['gold']
    return f"{it['q']}\n{'答案' if zh else 'Answer'}：{a}" if zh else f"{it['q']}\nAnswer: {a}"
texts = [render(it) for it in items]
# logic datasets with explicit reasoning chains
pw = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/opt/saga_loop/dl/sem/tasksource__proofwriter/data/train-*.parquet'))])
pw['QDep'] = pw['QDep'].astype(int); pw = pw[pw.QDep >= 1].sample(20000, random_state=3)
for r in pw.to_dict('records'): texts.append(f"Facts and rules: {r['theory']}\nStatement: {r['question']}\nIs the statement true, false, or unknown? Answer: {r['answer']}")
for r in pd.read_json('/opt/saga_loop/dl/sem/tasksource__logiqa-2.0-nli/train.jsonl', lines=True).to_dict('records'):
    texts.append(f"Passage: {r['premise']}\nStatement: {r['hypothesis']}\nDoes the passage logically entail the statement? Answer: {'yes' if r['label'] == 'entailment' else 'no'}")
for r in pd.read_json('/opt/saga_loop/dl/sem/tasksource__folio/folio_v2_train.jsonl', lines=True).to_dict('records'):
    texts.append(f"Premises: {r['premises']}\nConclusion: {r['conclusion']}\nBased only on the premises, the conclusion is: {r['label']}")
R.shuffle(texts); n = c = 0
with open(f'{O}/logic_text.jsonl', 'w') as g:
    for i in range(0, len(texts), 6):
        t = '\n\n'.join(texts[i:i + 6]); g.write(json.dumps(dict(text=t), ensure_ascii=False) + '\n'); n += 1; c += len(t)
print('logic_text docs', n, 'Mchars', round(c / 1e6), 'items', len(texts), flush=True)
s = json.load(open('/opt/saga_loop/code/src_k3.json')); s.append(['logic_text', f'{O}/logic_text.jsonl', 'lm', 99999999, 1.0, False])
json.dump(s, open('/opt/saga_loop/code/src_k3b.json', 'w'), indent=0); print('K3B_SRC_DONE', flush=True)
