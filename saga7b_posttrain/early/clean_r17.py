"""2026-11-25 R17 audit filter (v2: English code problems explained in Chinese keep only their verified code blocks) -> data/big/r17_code.clean.jsonl (original untouched):
drop code answers whose explanation is Chinese for an English problem (26%: teaches answering in the wrong language);
drop text-reasoning answers with repeated prose; strip the trailing check-mark emoji and the formulaic first line
("Let's analyze the passage/facts ... step by step.") from text-reasoning answers; the reasoning itself is unchanged."""
import json, re, collections
def zh(s): return len(re.findall(r'[一-鿿]', s)) / max(1, len(s))
def loop(t):
    w = t.split() if zh(t) < 0.2 else list(t); n = 6 if zh(t) < 0.2 else 10
    g = collections.Counter(tuple(w[i:i + n]) for i in range(0, max(0, len(w) - n), 2)); return bool(g) and g.most_common(1)[0][1] >= 4
OPEN = re.compile(r"^Let[’']s analyze (the|this)[^\n]{0,120}?(step by step|carefully)[^\n]{0,80}\.\s*\n+", re.I)
src = '/opt/saga_loop/data/big/r17_code.jsonl'; st = collections.Counter()
with open(src.replace('.jsonl', '.clean.jsonl'), 'w') as g:
    for l in open(src):
        r = json.loads(l); m = r['messages']; u = next(x['content'] for x in m if x['role'] == 'user'); a = m[-1]['content']
        prose = re.sub(r'```[\s\S]*?```', '', a)
        if zh(u) < 0.05 and zh(prose) > 0.2:
            blocks = re.findall(r'```python[\s\S]*?```', a)
            if r['src'] == 'r17_code' and blocks:     # keep the unit-test-verified code, drop the Chinese prose around it
                m[-1] = dict(m[-1], content='\n\n'.join(blocks)); st['code_only'] += 1
                g.write(json.dumps(dict(r, messages=m), ensure_ascii=False) + '\n'); st['kept'] += 1; continue
            st['drop_lang'] += 1; continue
        if r['src'] != 'r17_code':
            if loop(prose): st['drop_loop'] += 1; continue
            b = a
            a = re.sub(r'\s*✅\s*$', '', a); a = OPEN.sub('', a.lstrip(), count=1).lstrip('-\n ').lstrip()
            if a != b: st['edited'] += 1
            m[-1] = dict(m[-1], content=a)
        g.write(json.dumps(dict(r, messages=m), ensure_ascii=False) + '\n'); st['kept'] += 1
print('r17_code.clean', dict(st))
