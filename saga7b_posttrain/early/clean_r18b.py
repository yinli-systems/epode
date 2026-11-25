"""2026-11-25 R18 final filter: r18_style.clean.jsonl -> r18_style.clean2.jsonl. Drops the persona category (answers often do not
match the question) and cosplay (purple prose even after the rhetoric filter); in 'stop' drops replies in another language than the
last user turn and replies carrying a leaked character voice (Aye / mate / matey / Arr). tone / over-refusal / system-rule kept."""
import json, re, collections
def zh(s): return len(re.findall(r'[一-鿿]', s)) / max(1, len(s))
VOICE = re.compile(r"\b(Aye|mate|matey|Arr+|ye)\b", re.I)
st = collections.Counter()
with open('/opt/saga_loop/data/big/r18_style.clean2.jsonl', 'w') as g:
    for l in open('/opt/saga_loop/data/big/r18_style.clean.jsonl'):
        r = json.loads(l); s = r['src']; a = r['messages'][-1]['content']
        u = [x['content'] for x in r['messages'] if x['role'] == 'user'][-1]
        if s in ('r18_persona', 'r18_cosplay'): st['drop_' + s] += 1; continue
        if s == 'r18_stop' and ((zh(u) > 0.2) != (zh(a) > 0.2) or VOICE.search(a)): st['drop_stop'] += 1; continue
        g.write(l); st['kept_' + s] += 1
print('r18_style.clean2', dict(st))
