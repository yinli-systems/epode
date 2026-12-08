#!/usr/bin/env python3
"""Per-domain quality distributions from annotate17 labels, and the 'top tier' share each domain would keep under
document-level filtering. Token-weighted (by each sampled document's token count), since the mix is in tokens.

top tier:
  text  edu >= 3, knowledge >= 3, factual_errors == 0, not junk
  code  edu >= 3, correctness >= 2, not junk
  math  problems >= 1, wrong == 0, edu >= 3, not junk  (worked solutions all correct)
Also prints 95% Wilson intervals on the top-tier share, the style mix of text domains, and writes a JSON summary.
usage: analyze17.py --ann DIR [--out analysis17.json]
"""
import argparse, glob, json, math, os
from collections import Counter


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def num(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


def top(kind, l):
    if not isinstance(l, dict):
        return None
    junk = l.get('junk') is True
    if kind == 'text':
        return num(l.get('edu')) >= 3 and num(l.get('knowledge')) >= 3 and num(l.get('factual_errors')) == 0 and not junk
    if kind == 'code':
        return num(l.get('edu')) >= 3 and num(l.get('correctness')) >= 2 and not junk
    return num(l.get('problems')) >= 1 and num(l.get('wrong')) == 0 and num(l.get('edu')) >= 3 and not junk


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ann', required=True); ap.add_argument('--out', default='')
    a = ap.parse_args(); rep = {}
    print(f"{'domain':16s} {'kind':5s} {'n':>4s} {'edu':>5s} {'know':>5s} {'err%':>6s} {'junk%':>6s} {'TOP% tok':>9s} {'95% CI':>13s}  extra")
    for f in sorted(glob.glob(f'{a.ann}/*.jsonl')):
        rows = [json.loads(l) for l in open(f)]
        rows = [r for r in rows if isinstance(r.get('label'), dict)]
        if not rows:
            continue
        dom, kind = rows[0]['dom'], rows[0]['kind']
        w = [r['tokens'] for r in rows]; W = sum(w)
        wm = lambda key: sum(num(r['label'].get(key)) * r['tokens'] for r in rows) / W
        tops = [top(kind, r['label']) for r in rows]
        top_tok = sum(t for r, t in zip(rows, w) if top(kind, r['label'])) / W
        k = sum(1 for t in tops if t)
        row = dict(kind=kind, n=len(rows), edu=round(wm('edu'), 2), junk=round(100 * sum(t for r, t in zip(rows, w) if r['label'].get('junk') is True) / W, 1),
                   top_tokens=round(100 * top_tok, 1), top_docs=round(100 * k / len(rows), 1), top_ci=wilson(k, len(rows)))
        extra = ''
        if kind == 'text':
            row['knowledge'] = round(wm('knowledge'), 2)
            row['with_errors'] = round(100 * sum(t for r, t in zip(rows, w) if num(r['label'].get('factual_errors')) > 0) / W, 1)
            st = Counter(str(r['label'].get('style')) for r in rows); row['style'] = dict(st.most_common(4))
            extra = ' '.join(f'{s}:{c}' for s, c in st.most_common(3))
        elif kind == 'code':
            row['correct'] = round(100 * sum(t for r, t in zip(rows, w) if num(r['label'].get('correctness')) >= 2) / W, 1)
            extra = f"correct>=2: {row['correct']}%"
        else:
            P = sum(num(r['label'].get('problems')) for r in rows); Wr = sum(num(r['label'].get('wrong')) for r in rows)
            row['problem_error_rate'] = round(100 * Wr / max(1, P), 1); extra = f"problems wrong: {row['problem_error_rate']}%"
        rep[dom] = row
        print(f"{dom:16s} {kind:5s} {len(rows):4d} {row['edu']:5.2f} {row.get('knowledge', 0):5.2f} {row.get('with_errors', 0):6.1f} {row['junk']:6.1f} "
              f"{row['top_tokens']:9.1f} {str(row['top_ci']):>13s}  {extra}")
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
