#!/usr/bin/env python3
"""Second batch of benchmark-format training data (mid-training), filling the formats reports/mid7b_plan.md listed as
missing. Same rules as build_bench17.py (train / dev splits only, per-item 13-gram decontamination against every test
set, 1-5 solved items per document), same helpers.

  b17_cot_mathqa     MathQA train (29.8K): 5-option MC + rationale in the BBH / MMLU-Pro CoT template
                     "Answer: Let's think step by step. ... So the answer is (X)."
  b17_cot_ecqa       ECQA train (7.6K): CommonsenseQA questions with human explanations, same CoT template
  b17_cot_strategyqa StrategyQA train (1.6K): yes/no with the supporting facts as the rationale (BBH yes/no style)
  b17_logic_mc       LogiQA train (7.4K) + ReClor train (4.6K): passage + question + 4 options (AGIEval-LogiQA / LSAT style)
  b17_ml_mcq         EXAMS multilingual train (8K, 16 languages, native-language MC) and the C-Eval dev items (5 per
                     subject) in lm-eval's C-Eval template; the C-Eval / CMMLU validation and test items are never read
usage: build_bench17b.py --out /opt/data17/bench17b [--cap 40000]
"""
import argparse, ast, glob, json, os, random, re, time
from build_bench17 import L, build_index, clean, cot, ds, lm_mc, olmes_mc

OPT = re.compile(r"([a-e]) \) (.*?)(?= , [a-e] \) |$)")


def mathqa_options(s):
    m = OPT.findall(s)
    return [t.strip() for _, t in m] if len(m) == 5 else None


def ceval_subjects():
    """C-Eval subject -> Chinese name from lm-eval's task yamls (the exact description string the harness scores with)."""
    import lm_eval
    out = {}
    for f in glob.glob(os.path.join(os.path.dirname(lm_eval.__file__), 'tasks', 'ceval', 'ceval-valid_*.yaml')):
        y = open(f, encoding='utf-8').read()
        sub = os.path.basename(f)[len('ceval-valid_'):-5]
        m = re.search(r'以下是中国关于(.+?)考试的单项选择题', y)
        if m:
            out[sub] = m.group(1)
    return out


def items(cap):
    rng = random.Random(1718)
    def take(d):
        d = list(d); rng.shuffle(d); return d[:cap]
    for r in take(ds('allenai/math_qa')):
        o = mathqa_options(r['options']); g = 'abcde'.find(r['correct'].strip().lower())
        rat = re.sub(r'\s+', ' ', r['Rationale'].strip().strip('"')).strip()
        if o and 0 <= g < 5 and 20 < len(rat) < 1500:
            yield 'b17_cot_mathqa', cot(r['Problem'], o, g, rat)
            yield 'b17_cot_mathqa', lm_mc(r['Problem'], o, g)
    for r in take(ds('tasksource/ecqa')):
        o = [r[f'q_op{i}'] for i in range(1, 6)]
        if r.get('q_ans') not in o:
            continue
        g = o.index(r['q_ans']); rat = (r.get('taskB') or r.get('taskA_pos') or '').strip()
        if 20 < len(rat) < 1200:
            yield 'b17_cot_ecqa', cot(r['q_text'], o, g, rat)
    for r in take(ds('ChilleD/StrategyQA')):
        facts = r.get('facts'); facts = ast.literal_eval(facts) if isinstance(facts, str) and facts.startswith('[') else facts
        if not facts:
            continue
        rat = ' '.join(f.strip() for f in facts); ans = 'Yes' if str(r['answer']).lower() in ('true', '1', 'yes') else 'No'
        yield 'b17_cot_strategyqa', f"Q: {r['question'].strip()}\nA: Let's think step by step. {rat} So the answer is {ans}."
        yield 'b17_cot_strategyqa', f"Question: {r['question'].strip()}\nAnswer: {ans}"
    for r in take(ds('lucasmccabe/logiqa')):
        o = r['options']; o = ast.literal_eval(o) if isinstance(o, str) else o; g = int(r['correct_option'])
        if len(o) == 4:
            yield 'b17_logic_mc', lm_mc(r['context'].strip() + '\n' + r['query'].strip(), o, g)
            yield 'b17_logic_mc', olmes_mc(r['context'].strip() + '\n' + r['query'].strip(), o, g)
    for r in take(ds('metaeval/reclor')):
        o = r['answers']; o = ast.literal_eval(o) if isinstance(o, str) else o; g = int(r['label'])
        if len(o) == 4:
            yield 'b17_logic_mc', lm_mc(r['context'].strip() + '\n' + r['question'].strip(), o, g)
    for r in take(ds('mhardalov/exams', 'multilingual')):
        q = r['question']; q = ast.literal_eval(q) if isinstance(q, str) else q
        ch = q.get('choices', {}); texts, labels = ch.get('text', []), ch.get('label', [])
        if not texts or r['answerKey'] not in labels or len(texts) > 10:
            continue
        g = labels.index(r['answerKey'])
        yield 'b17_ml_mcq', lm_mc(q['stem'], texts, g)
    try:
        subs = ceval_subjects()
    except Exception as e:
        print('SKIP ceval subjects', e, flush=True); subs = {}
    for sub, zh in sorted(subs.items()):
        for r in ds('ceval/ceval-exam', sub, 'dev'):
            o = [r['A'], r['B'], r['C'], r['D']]; g = 'ABCD'.find(r['answer'].strip())
            if g < 0:
                continue
            yield 'b17_ml_mcq', f"以下是中国关于{zh}考试的单项选择题，请选出其中的正确答案。\n\n{r['question'].strip()}\n" + '\n'.join(f'{L[i]}. {x}' for i, x in enumerate(o)) + f"\n答案：{L[g]}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cap', type=int, default=40000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = build_index(); rng = random.Random(1717)
    by = {}; kept = drop = 0; drops = {}; t0 = time.time()
    for dom, body in items(a.cap):
        if clean(body, idx):
            by.setdefault(dom, []).append(body); kept += 1
        else:
            drop += 1; drops[dom] = drops.get(dom, 0) + 1
        if (kept + drop) % 10000 == 0:
            print('PROGRESS', kept + drop, 'items', round(time.time() - t0), 's  current', dom, flush=True)
    stats = {}
    for dom, bodies in by.items():
        rng.shuffle(bodies); n = 0
        with open(f'{a.out}/{dom}.jsonl', 'w') as f:
            i = 0
            while i < len(bodies):
                k = rng.randint(1, 5); doc = '\n\n'.join(bodies[i:i + k]); i += k
                f.write(json.dumps({'text': doc, 'n_items': min(k, len(bodies) - i + k)}, ensure_ascii=False) + '\n'); n += 1
        stats[dom] = dict(items=len(bodies), dropped=drops.get(dom, 0), docs=n, MB=round(os.path.getsize(f'{a.out}/{dom}.jsonl') / 1e6, 1))
        print('BENCH17B', dom, json.dumps(stats[dom]), flush=True)
    json.dump(dict(stats=stats, kept=kept, dropped_contaminated=drop), open(f'{a.out}/stats.json', 'w'), indent=1)
    print('BENCH17B_DONE kept', kept, 'dropped (13-gram hit)', drop, flush=True)


if __name__ == '__main__':
    main()
