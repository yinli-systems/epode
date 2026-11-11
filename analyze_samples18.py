#!/usr/bin/env python3
"""Why the model got generative benchmark items wrong: reads lm-eval --log_samples files and sorts every item into
one category. the small model of the video-editing model.

Categories (first that applies): correct; loop_to_limit (used all max_gen_toks tokens AND ends in a repetition loop:
degenerate decoding); truncated (used all max_gen_toks tokens without a loop: the answer did not fit); no_answer (stopped
early, but the task's answer filter found nothing, e.g. no "So the answer is" for BBH: a format failure); repetition
(stopped early with a loop inside); wrong_answer (well-formed answer, wrong value).
Also per task: share of responses with an arithmetic slip ("a op b = c" that does not hold), predicted-option
distribution for multiple-choice tasks vs the gold distribution (position or label bias), response length.

Writes <out>/summary.json (counts only) and <out>/examples/<task>.jsonl (a few items per category, WITH test text:
keep on the eval machine, never in git).
usage: analyze_samples18.py <results_dir> <out_dir> <tokenizer.json> [--examples 5]
"""
import collections, glob, json, os, re, sys
from tokenizers import Tokenizer

res, out, tokp = sys.argv[1:4]
nex = int(sys.argv[sys.argv.index('--examples') + 1]) if '--examples' in sys.argv else 5
tok = Tokenizer.from_file(tokp)
os.makedirs(f'{out}/examples', exist_ok=True)
METRICS = ('exact_match', 'math_verify', 'acc', 'em', 'f1')
ARITH = re.compile(r'(-?\d[\d,]*\.?\d*)\s*([+\-*/×x÷])\s*(-?\d[\d,]*\.?\d*)\s*=\s*(-?\d[\d,]*\.?\d*)')
OPT = re.compile(r'^\(?([A-R])\)?$')


def find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def num(s):
    return float(s.replace(',', ''))


def arith_slip(text):
    for a, op, b, c in ARITH.findall(text):
        try:
            a, b, c = num(a), num(b), num(c)
            v = {'+': a + b, '-': a - b, '*': a * b, 'x': a * b, '×': a * b, '/': a / b if b else None, '÷': a / b if b else None}[op]
        except (ValueError, KeyError, ZeroDivisionError):
            continue
        if v is not None and abs(v - c) > 1e-6 * max(1.0, abs(c)) + 0.011:
            return True
    return False


LOOP = re.compile(r'(.{8,120}?)\1{3,}', re.S)


def repetition(text):
    parts = [p.strip() for p in re.split(r'(?<=[.!?\n])\s+', text) if len(p.strip()) > 12]
    return any(n >= 3 for n in collections.Counter(parts).values()) or bool(LOOP.search(text[-1500:]))


summary = {}
for f in sorted(glob.glob(f'{res}/**/samples_*.jsonl', recursive=True)):
    task = re.sub(r'_\d{4}-\d\d-\d\dT.*$', '', os.path.basename(f))[len('samples_'):]
    by_filter = collections.defaultdict(list)
    for line in open(f):
        r = json.loads(line); by_filter[r.get('filter', 'none')].append(r)
    for filt, rows in by_filter.items():
        name = task if len(by_filter) == 1 else f'{task}/{filt}'
        metric = next((m for m in METRICS if m in rows[0]), None)
        maxtok = find(rows[0]['arguments'], 'max_gen_toks') or 256
        cats, ex = collections.Counter(), collections.defaultdict(list)
        pred, gold, lens, slips = collections.Counter(), collections.Counter(), [], 0
        for r in rows:
            resp = r['resps'][0][0] if r['resps'] and r['resps'][0] else ''
            fr = r['filtered_resps'][0] if r['filtered_resps'] else ''
            fr = fr if isinstance(fr, str) else json.dumps(fr)
            ntok = len(tok.encode(resp).ids); lens.append(ntok)
            ok = bool(r.get(metric)) if metric else False
            rep = repetition(resp)
            if ok:
                c = 'correct'
            elif ntok >= maxtok - 1:
                c = 'loop_to_limit' if rep else 'truncated'
            elif fr.strip() in ('', '[invalid]', '[]', 'None'):
                c = 'no_answer'
            elif rep:
                c = 'repetition'
            else:
                c = 'wrong_answer'
            cats[c] += 1; slips += arith_slip(resp)
            m = OPT.match(fr.strip()); g = OPT.match(str(r.get('target', '')).strip())
            if m and g:
                pred[m.group(1)] += 1; gold[g.group(1)] += 1
            if len(ex[c]) < nex:
                ex[c].append(dict(doc_id=r['doc_id'], target=r.get('target'), extracted=fr, response=resp[:3000], tokens=ntok))
        n = len(rows)
        summary[name] = dict(n=n, metric=metric, max_gen_toks=maxtok, **{k: round(100 * cats[k] / n, 1) for k in
                             ('correct', 'loop_to_limit', 'truncated', 'no_answer', 'repetition', 'wrong_answer')},
                             arith_slip_pct=round(100 * slips / n, 1), mean_tokens=round(sum(lens) / n, 1),
                             **({'pred_options': dict(sorted(pred.items())), 'gold_options': dict(sorted(gold.items()))} if pred else {}))
        with open(f'{out}/examples/{name.replace("/", "__")}.jsonl', 'w') as g:
            for c, items in ex.items():
                for it in items:
                    g.write(json.dumps(dict(category=c, **it), ensure_ascii=False) + '\n')
json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
for k, v in summary.items():
    print('ANALYSIS', k, json.dumps({a: b for a, b in v.items() if a not in ('pred_options', 'gold_options')}), flush=True)
