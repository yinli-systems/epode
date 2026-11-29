"""Judge labels -> fastText training files per key (en/zh/math/code), 90/10 split by hash of id.
Label = round(judge score 0-5). Text = document view from the prompt (after <document>), featurised like quality_score.feats.
Usage: build_clf_data.py PROMPTS_DIR LABELS_PARSED OUT_DIR"""
import sys, glob, json, os, re, hashlib, unicodedata
CJK = re.compile('([㐀-鿿豈-﫿　-〿＀-￯])')
def feats(t):
    t = unicodedata.normalize('NFKC', t).lower(); t = t[:3000] + ' ' + t[-500:]
    t = CJK.sub(r' \1 ', t); return ' '.join(t.split())
pd, lp, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
lab = {}
for l in open(lp):
    r = json.loads(l); lab[r['id']] = r
fo = {}
for f in glob.glob(f'{pd}/*/part-*.jsonl'):
    key = f.split('/')[-2]
    for l in open(f):
        r = json.loads(l); L = lab.get(r['id'])
        if not L: continue
        doc = r['prompt'].split('<document>\n', 1)[1].rsplit('\n</document>', 1)[0]
        split = 'valid' if int(hashlib.md5(r['id'].encode()).hexdigest(), 16) % 10 == 0 else 'train'
        k = (key, split)
        if k not in fo: fo[k] = open(f'{out}/{key}.{split}.txt', 'w')
        fo[k].write(f"__label__{int(round(min(5, max(0, L['score']))))} {feats(doc)}\n")
print({f'{a}.{b}': 1 for a, b in fo})
