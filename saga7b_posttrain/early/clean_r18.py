"""2026-11-25 R18 style audit filter -> data/big/r18_style.clean.jsonl (original untouched). Drops answers with the
"not X, (but) Y" rhetoric to avoid ("你不是在 X，你是在 Y" / "It's not X, it's Y"), empty short-line prose-poems that do
not answer, and meta sign-offs ("No fluff. Just facts."). 28% of the set; worst in persona (53%), cosplay (37%), tone (35%)."""
import json, re, collections, random
NOTX_ZH = re.compile(r'(不是[^。！？\n]{1,24}[，,—\-]+\s*(而)?(是|你是|我是|它是|这是))|(你不是在[^。\n]{1,20}[，,]\s*你是在)')
NOTX_EN = re.compile(r"(\b(it'?s|you'?re|this is|that'?s|i'?m)\s+not\s+[^.\n]{1,40}?[,;—-]+\s*(it'?s|you'?re|this is|that'?s|i'?m|but)\b)|(\bnot\s+\w+[^.\n]{0,30}\.\s+not\s+\w+)", re.I)
META = re.compile(r'(No fluff|Just facts|不废话|不绕弯|简单直接|直说了)', re.I)
def poetic(a):
    ls = [l for l in a.split('\n') if l.strip()]
    return len(ls) >= 6 and sum(len(l.strip()) < 28 for l in ls) / len(ls) > 0.7 and '```' not in a and not re.search(r'^\s*(\d+\.|-|\*)\s', a, re.M)
src = '/opt/saga_loop/data/big/r18_style.jsonl'; st = collections.Counter(); kept = []
with open(src.replace('.jsonl', '.clean.jsonl'), 'w') as g:
    for l in open(src):
        r = json.loads(l); a = r['messages'][-1]['content']
        if NOTX_ZH.search(a) or NOTX_EN.search(a) or poetic(a) or META.search(a[-200:]): st['drop'] += 1; continue
        g.write(l); st['kept'] += 1; kept.append(r)
print('r18_style.clean', dict(st))
R = random.Random(5)
for s in ('r18_persona', 'r18_cosplay', 'r18_tone'):
    for r in R.sample([x for x in kept if x['src'] == s], 2):
        u = next(x['content'] for x in r['messages'] if x['role'] == 'user')
        print(f'[{s}] USER:', repr(u[-160:])); print('      ASST:', repr(r['messages'][-1]['content'][:330]))
