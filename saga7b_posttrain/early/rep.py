"""Repetition / loop audit of a chat_eval transcript file. usage: rep.py FILE.jsonl -> JSON"""
import json, sys, re
sys.path.insert(0, '/opt/saga_loop/code')
from stopclean import stop_stats
from collections import Counter
def units(s):  # words for latin, chars for CJK
    return re.findall(r'[一-鿿]|[A-Za-z0-9\']+', s)
def rep_frac(u, n):
    g = [tuple(u[i:i+n]) for i in range(len(u) - n + 1)]
    if not g: return 0.0
    c = Counter(g); return sum(v - 1 for v in c.values() if v > 1) / len(g)
def looped(s):  # a 20+ char span repeated 3+ times
    return bool(re.search(r'(.{20,}?)(?:\s*\1){2,}', s, re.S))
def lcs_frac(a, b, n=8):
    ua, ub = units(a), units(b)
    if len(ua) < n: return 0.0
    gb = {tuple(ub[i:i+n]) for i in range(len(ub) - n + 1)}
    g = [tuple(ua[i:i+n]) for i in range(len(ua) - n + 1)]
    return sum(x in gb for x in g) / max(1, len(g))
R = [json.loads(l) for l in open(sys.argv[1])]
m = dict(signoff=0, endq=0, abrupt=0, n=0, rep4=0, loops=0, trunc=0, copy_prev=0, n2=0, empty=0, wrong_lang=0, len=0)
openers = Counter(); tmpl_conv = 0; tmpl_max = []
def sent_openers(s):
    out = []
    for x in re.split(r'[。！？!?\n]|(?<=[.])\s', s):
        u = units(x)
        if len(u) >= 4: out.append(' '.join(u[:4]))
    return out
for r in R:
    prev = None; so = Counter()
    for t in r['conv']:
        if t['role'] != 'assistant': continue
        s = t['content']; u = units(s); m['n'] += 1; m['len'] += len(u)
        m['rep4'] += rep_frac(u, 4); m['loops'] += looped(s); m['trunc'] += t.get('finish') == 'length'; m['empty'] += len(u) < 3
        if r.get('lang') == 'zh' and len(re.findall(r'[一-鿿]', s)) < 0.2 * max(1, len(s)): m['wrong_lang'] += 1
        ss = stop_stats(s); m['signoff'] += ss['signoff']; m['endq'] += ss['ends_question']; m['abrupt'] += ss['abrupt'] and t.get('finish') != 'length'
        openers[' '.join(u[:3])] += 1; so.update(sent_openers(s))
        if prev is not None: m['copy_prev'] += lcs_frac(s, prev); m['n2'] += 1
        prev = s
    mx = max(so.values()) if so else 0; tmpl_max.append(mx); tmpl_conv += mx >= 3
n = max(1, m['n'])
out = dict(n=m['n'], rep4_pct=round(100 * m['rep4'] / n, 2), loop_pct=round(100 * m['loops'] / n, 2), trunc_pct=round(100 * m['trunc'] / n, 2),
           empty_pct=round(100 * m['empty'] / n, 2), zh_wrong_lang=m['wrong_lang'], avg_len=round(m['len'] / n),
           copy_prev_pct=round(100 * m['copy_prev'] / max(1, m['n2']), 2), top_opener_pct=round(100 * openers.most_common(1)[0][1] / n, 1),
           top_openers=openers.most_common(5), signoff_pct=round(100 * m['signoff'] / n, 2), ends_question_pct=round(100 * m['endq'] / n, 2), abrupt_pct=round(100 * m['abrupt'] / n, 2), template_conv_pct=round(100 * tmpl_conv / max(1, len(R)), 2))
print(json.dumps(out, ensure_ascii=False))
