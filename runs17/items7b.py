"""Item-level analysis of fulleval7b.py sample logs (<dir>/*/*.samples.jsonl): where the checkpoint loses points.
Multiple choice: predicted-option vs gold-option distribution (position / letter bias), accuracy per gold position, how often
the gold option is the runner-up, accuracy by question length, per subject. Generation: failure classes per task (no answer,
ran to the token limit, repetition loop, wrong arithmetic line, syntax error), most frequent answers, accuracy by difficulty.
usage: items7b.py DIR [DIR...] > report.json      (prints a readable summary to stderr)"""
import collections, glob, json, re, sys
C = collections.Counter
rows = collections.defaultdict(list)
for d in sys.argv[1:]:
    for p in glob.glob(d + '/*/*.samples.jsonl'):
        for l in open(p):
            r = json.loads(l); rows[r['task']].append(r)
out = {}
def say(*a): print(*a, file=sys.stderr)
def J(s):
    try: return json.loads(s)
    except Exception: return None
def loop(t):
    """a line or 40-char span repeated 4+ times: the output fell into a repetition loop"""
    ls = [x.strip() for x in t.split('\n') if len(x.strip()) > 12]
    if ls and C(ls).most_common(1)[0][1] >= 4: return True
    return bool(re.search(r'(.{40,}?)\1{3,}', t, re.S))
def pct(a, b): return round(100 * a / b, 2) if b else None
def bucket(xs, key, val, edges):
    b = collections.defaultdict(list)
    for x in xs:
        k = key(x); b[sum(k > e for e in edges)].append(val(x))
    return {f'<= {edges[i]}' if i < len(edges) else f'> {edges[-1]}': (len(v), pct(sum(v), len(v))) for i, v in sorted(b.items())}

def mc(task, rs):
    n = len(rs); pred = C(); gold = C(); ok_by_gold = collections.defaultdict(list); second = 0; marg_ok = []; marg_bad = []; nopt = C()
    lens = []
    for r in rs:
        ll = J(r['resps']); doc = J(r['doc']) or {}
        if not ll: continue
        v = [x[0] for x in ll]; t = r.get('target')
        g = t if isinstance(t, int) else int(t) if str(t).lstrip('-').isdigit() else int(doc['answer']) - 1 if task == 'winogrande' and str(doc.get('answer', '')).isdigit() else doc.get('answer_index') if 'answer_index' in doc else 'ABCDEFGHIJ'.find(str(t).strip())
        if g is None or g < 0 or g >= len(v): continue
        p = max(range(len(v)), key=v.__getitem__); o = sorted(range(len(v)), key=lambda i: -v[i])
        pred[p] += 1; gold[g] += 1; ok_by_gold[g].append(p == g); nopt[len(v)] += 1
        if p != g and len(o) > 1 and o[1] == g: second += 1
        (marg_ok if p == g else marg_bad).append(v[o[0]] - v[o[1]] if len(o) > 1 else 0)
        q = doc.get('question') or doc.get('ctx') or doc.get('goal') or doc.get('sentence') or doc.get('passage') or ''
        lens.append((len(q if isinstance(q, str) else json.dumps(q)), p == g))
    m = sum(pred.values()); acc = pct(sum(sum(v) for v in ok_by_gold.values()), m)
    K = max(nopt) if nopt else 0
    res = dict(n=m, acc=acc, options=dict(nopt), pred_share=[pct(pred[i], m) for i in range(K)], gold_share=[pct(gold[i], m) for i in range(K)],
               acc_by_gold=[pct(sum(ok_by_gold[i]), len(ok_by_gold[i])) for i in range(K)], gold_is_runner_up_pct_of_errors=pct(second, m - round(acc * m / 100)) if acc is not None else None,
               mean_margin_right=round(sum(marg_ok) / max(1, len(marg_ok)), 3), mean_margin_wrong=round(sum(marg_bad) / max(1, len(marg_bad)), 3),
               acc_by_question_chars=bucket(lens, lambda x: x[0], lambda x: x[1], [100, 250, 600, 1500]))
    return res

def text(r):
    x = J(r['resps']); 
    while isinstance(x, list) and x: x = x[0]
    return x if isinstance(x, str) else ''
def gen_common(rs, okkey):
    seen = {}; 
    for r in rs:
        if okkey in r and (r.get('filter') in (None, 'none', 'flexible-extract', 'remove_whitespace', 'create_test', 'get-answer') or r['doc_id'] not in seen): seen[r['doc_id']] = r
    return list(seen.values())

def gsm(rs):
    rs = [r for r in rs if r.get('filter') == 'flexible-extract'] or rs
    cls = C(); steps = []; 
    for r in rs:
        t = text(r); ok = r.get('exact_match', 0) == 1; doc = J(r['doc']) or {}
        ns = (doc.get('answer') or '').count('<<'); steps.append((ns, ok))
        first = t.split('\n\nQ:')[0]
        bad = 0; tot = 0
        for a, op, b, c in re.findall(r'(\d+(?:\.\d+)?)\s*([-+x*/÷])\s*(\d+(?:\.\d+)?)\s*=\s*\$?(\d+(?:\.\d+)?)', first.replace(',', '')):
            a, b, c = float(a), float(b), float(c); tot += 1
            v = a + b if op == '+' else a - b if op == '-' else a * b if op in 'x*' else (a / b if b else None)
            if v is None or abs(v - c) > 1e-6 * max(1, abs(c)) + 0.006: bad += 1
        k = 'correct' if ok else 'loop' if loop(first) else 'no "The answer is"' if 'The answer is' not in first else 'wrong arithmetic in a written equation' if bad else 'equations right, reasoning wrong' if tot else 'no equation written'
        cls[k] += 1
    return dict(n=len(rs), acc=pct(cls['correct'], len(rs)), classes=dict(cls.most_common()), acc_by_gold_steps={k: (len(v), pct(sum(v), len(v))) for k, v in sorted(collections.defaultdict(list, {s: [o for ss, o in steps if ss == s] for s in set(s for s, _ in steps)}).items())},
                continues_with_new_question=pct(sum('\n\nQ:' in text(r) for r in rs), len(rs)))

def math(rs):
    cls = C(); lev = collections.defaultdict(list)
    for r in rs:
        t = text(r); ok = max(r.get('exact_match', 0), r.get('math_verify', 0)) == 1; doc = J(r['doc']) or {}
        lev[str(doc.get('level'))].append(ok)
        k = 'correct' if ok else 'loop' if loop(t) else 'no final answer line' if 'Final Answer' not in t else 'long (>2500 chars) then wrong' if len(t) > 2500 else 'wrong answer'
        cls[k] += 1
    return dict(n=len(rs), exact=pct(sum(r.get('exact_match', 0) for r in rs), len(rs)), verify=pct(sum(r.get('math_verify', 0) for r in rs), len(rs)), classes=dict(cls.most_common()),
                by_level={k: (len(v), pct(sum(v), len(v))) for k, v in sorted(lev.items())})

def qa(rs, key='exact_match'):
    ans = C(); ok = 0; first = collections.defaultdict(list)
    for r in rs:
        t = text(r).strip().split('\n')[0][:60]; ans[t.lower()] += 1; o = r.get(key, 0) == 1; ok += o
        q = (J(r['doc']) or {}).get('question', ''); first[(q.split() or ['?'])[0].lower()].append(o)
    top = ans.most_common(12)
    return dict(n=len(rs), acc=pct(ok, len(rs)), distinct_answers=len(ans), top_answers=top, share_of_top12=pct(sum(c for _, c in top), len(rs)), empty=pct(ans[''], len(rs)),
                by_first_word={k: (len(v), pct(sum(v), len(v))) for k, v in sorted(first.items(), key=lambda kv: -len(kv[1]))[:10]})

def code(rs, key):
    cls = C()
    for r in rs:
        t = text(r); ok = r.get(key, 0) == 1
        body = t
        try: compile(body if body.lstrip().startswith(('def ', 'import ', 'from ', 'class ')) else 'def f():\n' + (body if body.startswith((' ', '\t')) else '    ' + body.replace('\n', '\n    ')), 'x', 'exec'); syn = False
        except Exception: syn = True
        k = 'pass' if ok else 'empty' if not t.strip() else 'loop' if loop(t) else 'does not parse' if syn else 'parses, fails tests'
        cls[k] += 1
    return dict(n=len(rs), acc=pct(cls['pass'], len(rs)), classes=dict(cls.most_common()))

MCQ = ('hellaswag', 'arc_', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq', 'commonsense_qa', 'mmlu', 'leaderboard_mmlu_pro')
agg = collections.defaultdict(list)
for task, rs in sorted(rows.items()):
    if task.startswith('mmlu_') : agg['mmlu (all subjects)'] += rs
    if task.startswith('bbh_'): agg['bbh (all)'] += rs
    if task.startswith('minerva_'): agg['MATH (all)'] += rs
for task, rs in sorted(list(rows.items()) + list(agg.items())):
    try:
        if task.startswith(('gsm8k',)): out[task] = gsm(rs)
        elif task.startswith(('minerva', 'MATH')): out[task] = math(rs)
        elif task.startswith(('triviaqa', 'nq_open')): out[task] = qa(gen_common(rs, 'exact_match'))
        elif task.startswith('drop'): 
            num = [r for r in rs if re.fullmatch(r'[\d.,]+', str((J(r['doc']) or {}).get('answers', [['']])[0][0] if (J(r['doc']) or {}).get('answers') else ''))]
            out[task] = dict(n=len(rs), em=pct(sum(r.get('em', 0) for r in rs), len(rs)), f1=pct(sum(r.get('f1', 0) for r in rs), len(rs)), numeric_gold=(len(num), pct(sum(r.get('em', 0) for r in num), len(num))), loops=pct(sum(loop(text(r)) for r in rs), len(rs)))
        elif task.startswith(('humaneval', 'mbpp')): out[task] = code(rs, 'pass@1')
        elif task.startswith('bbh'):
            rs2 = gen_common(rs, 'exact_match'); out[task] = dict(n=len(rs2), acc=pct(sum(r.get('exact_match', 0) for r in rs2), len(rs2)), no_answer_phrase=pct(sum('the answer is' not in text(r).lower() for r in rs2), len(rs2)), loops=pct(sum(loop(text(r)) for r in rs2), len(rs2)))
        elif task.startswith(MCQ): out[task] = mc(task, rs)
    except Exception as e:
        out[task] = dict(error=repr(e)[:200])
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
for t, v in out.items():
    if not t.startswith(('mmlu_', 'bbh_cot')) or t.startswith('mmlu (') : say(t, json.dumps(v, ensure_ascii=False)[:900])
