#!/usr/bin/env python3
"""Audit of chat data v1 (2026-11-22) against the chat goals: reply length per source (tokens of our Canto tokenizer when
available, else chars/4 EN, chars/1.6 ZH), Markdown headers / bullet lists / bold-label lists, AI-cliche ("slop") phrase
rate, multi-turn share, drop reasons. Output: one table (stdout) + JSON (--out).
usage: audit_v1.py raw.jsonl [--out audit.json]"""
import collections, json, re, statistics, sys

SLOP_EN = [r"\bcertainly!", r"\bi'?d be (happy|glad) to\b", r"\bgreat question\b", r"\bit'?s (important|worth) (to note|noting)\b",
           r"\bin conclusion\b", r"\bi hope this helps\b", r"\bfeel free to\b", r"\bdelve\b", r"\btapestry\b", r"\btestament to\b",
           r"\bnavigat(e|ing) the\b", r"\bin today'?s (fast-paced|digital)\b", r"\bnot (just|only) .{1,40}, (but|it'?s)\b",
           r"\blet me know if\b", r"\babsolutely!", r"\bas an ai\b", r"\boverall,", r"\bultimately,"]
SLOP_ZH = ["当然", "我很乐意", "这是一个很好的问题", "好问题", "值得注意的是", "总而言之", "总的来说", "希望对你有帮助", "希望这能帮到你",
           "不仅仅是", "作为一个AI", "作为AI", "综上所述", "首先，", "其次，", "最后，"]
RX_EN = [re.compile(p, re.I) for p in SLOP_EN]


def toklen(s, lang):
    return len(s) / (1.6 if lang == 'zh' else 4.0)


def main():
    p = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    S = collections.defaultdict(lambda: collections.defaultdict(list)); drops = collections.Counter(); kept = collections.Counter()
    for l in open(p):
        r = json.loads(l); s = r['src']; lang = r.get('lang', 'en')
        if r.get('drop'):
            drops[(s, r['drop'])] += 1; continue
        a = [m['content'] for m in r['messages'] if m['role'] == 'assistant']
        if not a:
            drops[(s, 'no_assistant')] += 1; continue
        kept[s] += 1; d = S[s]
        d['turns'].append(len(a))
        for x in a:
            d['len'].append(toklen(x, lang))
            d['hdr'].append(bool(re.search(r'(?m)^#{1,4} ', x)))
            d['list'].append(bool(re.search(r'(?m)^\s*([-*•]|\d+[.)]) ', x)))
            d['boldlab'].append(bool(re.search(r'(?m)^\s*([-*•]|\d+[.)])?\s*\*\*[^*]{1,40}\*\*[:：]', x)))
            n = sum(1 for rx in RX_EN if rx.search(x)) if lang == 'en' else sum(1 for w in SLOP_ZH if w in x)
            d['slop'].append(n > 0); d['slopn'].append(n)
    rows = []
    for s, d in sorted(S.items(), key=lambda kv: -len(kv[1]['len'])):
        L = sorted(d['len']); q = lambda f: round(L[min(len(L) - 1, int(f * len(L)))])
        rows.append(dict(src=s, convs=kept[s], replies=len(L), multi_turn=round(100 * sum(t > 1 for t in d['turns']) / len(d['turns']), 1),
                         p10=q(.1), median=q(.5), p90=q(.9), le80=round(100 * sum(x <= 80 for x in L) / len(L), 1),
                         gt250=round(100 * sum(x > 250 for x in L) / len(L), 1), headers=round(100 * statistics.mean(d['hdr']), 1),
                         lists=round(100 * statistics.mean(d['list']), 1), boldlabel=round(100 * statistics.mean(d['boldlab']), 1),
                         slop=round(100 * statistics.mean(d['slop']), 1)))
    allL = [x for d in S.values() for x in d['len']]
    tot = dict(src='ALL', convs=sum(kept.values()), replies=len(allL), median=round(statistics.median(allL)),
               le80=round(100 * sum(x <= 80 for x in allL) / len(allL), 1), gt250=round(100 * sum(x > 250 for x in allL) / len(allL), 1),
               headers=round(100 * statistics.mean([h for d in S.values() for h in d['hdr']]), 1),
               lists=round(100 * statistics.mean([h for d in S.values() for h in d['list']]), 1),
               slop=round(100 * statistics.mean([h for d in S.values() for h in d['slop']]), 1))
    cols = ['src', 'convs', 'replies', 'multi_turn', 'p10', 'median', 'p90', 'le80', 'gt250', 'headers', 'lists', 'boldlabel', 'slop']
    print(' | '.join(cols))
    for r in rows + [tot]:
        print(' | '.join(str(r.get(c, '')) for c in cols))
    print('DROPS', drops.most_common(25))
    if out:
        json.dump(dict(rows=rows, total=tot, drops={f'{a}|{b}': n for (a, b), n in drops.items()}), open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
