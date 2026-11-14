#!/usr/bin/env python3
"""Read-only: deeper look at per-question outputs (three-step average, step 20,000).
MC: predicted vs gold option distribution, accuracy by gold position, by subject (MMLU-Pro), confidence.
Gen: GSM8K / HumanEval / MBPP failure categories and examples.
usage: python3 ana25b.py <soup_dir> <out.json>"""
import ast, json, os, re, sys, statistics as st, collections, random
root, outp = sys.argv[1], sys.argv[2]
out = {}
def J(x):
    if not isinstance(x, str): return x
    for tail in ('', '"]]', '"]', '"}', '"]}'):
        try: return json.loads(x + tail)
        except Exception: pass
    return x
def lls_of(r):
    fr = J(r.get('filtered') or r.get('filtered_resps') or r.get('resps'))
    vals = []
    for x in fr:
        while isinstance(x, list) and x and isinstance(x[0], list): x = x[0]
        v = x[0] if isinstance(x, list) else x
        vals.append(float(v))
    return vals
def mc(path, name, subj_key=None):
    if not os.path.exists(path): return
    rows = [json.loads(l) for l in open(path)]
    for r in rows: r['doc'] = J(r['doc'])
    pred, gold = collections.Counter(), collections.Counter(); byg = collections.defaultdict(list); bys = collections.defaultdict(list)
    margins_right, margins_wrong = [], []
    for r in rows:
        try: lls = lls_of(r)
        except Exception: continue
        g = r.get('target')
        if isinstance(g, str):
            g = ord(g.strip().upper()[0]) - 65 if g.strip() and g.strip()[0].isalpha() and len(g.strip()) <= 3 else None
        p = max(range(len(lls)), key=lambda i: lls[i]); srt = sorted(lls, reverse=True)
        pred[p] += 1
        if isinstance(g, int):
            gold[g] += 1; ok = p == g; byg[g].append(ok)
            (margins_right if ok else margins_wrong).append(srt[0] - srt[1])
            if subj_key:
                s = r['doc'].get(subj_key, '?'); bys[s].append(ok)
    n = sum(pred.values()) or 1
    out[name] = dict(n=n, acc=round(st.mean([x for v in byg.values() for x in v]), 4),
                     pred_dist={chr(65+k): round(v/n, 3) for k, v in sorted(pred.items())},
                     gold_dist={chr(65+k): round(v/n, 3) for k, v in sorted(gold.items())},
                     acc_by_gold={chr(65+k): round(st.mean(v), 3) for k, v in sorted(byg.items())},
                     margin_med_right=round(st.median(margins_right), 3) if margins_right else None,
                     margin_med_wrong=round(st.median(margins_wrong), 3) if margins_wrong else None,
                     by_subject={k: (round(st.mean(v), 3), len(v)) for k, v in sorted(bys.items(), key=lambda kv: st.mean(kv[1]))} if bys else None)
mc(f'{root}/pro/leaderboard_mmlu_pro.samples.jsonl', 'mmlu_pro', 'category')
mc(f'{root}/mmlu/mmlu.samples.jsonl', 'mmlu', None)
mc(f'{root}/core/arc_challenge.samples.jsonl', 'arc_challenge')
mc(f'{root}/hs/hellaswag.samples.jsonl', 'hellaswag')
# GSM8K
p = f'{root}/gsm/gsm8k_cot.samples.jsonl'
if os.path.exists(p):
    rows = [json.loads(l) for l in open(p) if '"strict-match"' in l]
    for r in rows: r['doc'] = J(r['doc'])
    def txt(r):
        x = J(r['resps'])
        while isinstance(x, list): x = x[0]
        return x
    cat = collections.Counter(); ex = collections.defaultdict(list); rng = random.Random(1)
    for r in rows:
        t = txt(r); gold = r['doc']['answer'].split('####')[-1].strip().replace(',', '')
        ok = r.get('exact_match') == 1
        if ok: cat['correct'] += 1; continue
        nums = re.findall(r'-?\d[\d,]*\.?\d*', t)
        if gold in [n.replace(',', '').rstrip('.') for n in nums]: c = 'gold number appears but final answer differs'
        elif 'The answer is' not in t: c = 'no final "The answer is"'
        else: c = 'wrong final answer'
        cat[c] += 1
        if len(ex[c]) < 4: ex[c].append(dict(q=r['doc']['question'][:400], gold=gold, out=t[:900]))
    out['gsm8k'] = dict(categories=dict(cat), examples=ex)
# HumanEval / MBPP
for name, p in (('humaneval', f'{root}/he/humaneval.samples.jsonl'), ('mbpp', f'{root}/mbpp/mbpp.samples.jsonl')):
    if not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p)]
    cat = collections.Counter(); ex = collections.defaultdict(list)
    for r in rows:
        r['doc'] = J(r['doc'])
        x = J(r['resps'])
        while isinstance(x, list): x = x[0]
        f = J(r.get('filtered') or r.get('filtered_resps'))
        while isinstance(f, list): f = f[0]
        code = f if isinstance(f, str) else x
        passed = (r.get('pass@1', r.get('pass_at_1', 0)) or 0) > 0
        if passed: cat['pass'] += 1; continue
        prompt = r['doc'].get('prompt', '') if name == 'humaneval' else ''
        try: ast.parse(prompt + code if name == 'humaneval' else code); syn = True
        except Exception: syn = False
        if not code.strip(): c = 'empty'
        elif not syn: c = 'syntax error / cut off'
        elif len(x) > 1500: c = 'very long output'
        else: c = 'runs but wrong'
        cat[c] += 1
        if len(ex[c]) < 3: ex[c].append(dict(task=(str(r['doc'].get('task_id', '')) + ' ' + str(r['doc'].get('text', ''))[:200]) if isinstance(r['doc'], dict) else str(r['doc'])[:200], out=code[:700]))
    out[name] = dict(categories=dict(cat), examples=ex)
json.dump(out, open(outp, 'w'), indent=1, ensure_ascii=False)
print('ANA25B_DONE')
