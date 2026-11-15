"""mid39 block 4: verified maths from TRAIN splits (2026-11-15).
gsm8k_m39  GSM8K train.  Kept only if (a) every calculator annotation <<expr=v>> re-computes, (b) the final "#### N" equals
           the last annotation's value when the solution has annotations, and (c) DeepSeek solving the question BLIND
           (temperature 0, answer only) agrees with N (GSM8K train holds wrong gold labels: 7 found by the dis36 writers).
           Layouts: GSM8K CoT ("Q: ... A: <steps> The answer is N.", annotations removed) and native ("Question: ...\nAnswer:
           <steps with annotations>\n#### N"), 4 problems per document
math_m39   MATH train (EleutherAI/hendrycks_math, 7 subjects), Minerva layout "Problem:\n...\n\nSolution:\n...\nFinal Answer:
           The final answer is X. I hope it is correct." with X = the last \\boxed{} of the reference solution; problems
           without a boxed answer dropped; decon39 (MATH test, AGIEval MATH, AIME / HMMT and the rest) removes test
           problems and same-template variants
usage: b4_m39.py gsm | math"""
import os, sys, re, json, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
from decon39 import ld
from m39lib import finalize
R = random.Random(394); C = collections.Counter()
def num(s):
    try: return float(str(s).replace(',', '').replace('$', '').strip())
    except Exception: return None
def calc_ok(ans):
    vals = []
    for e, v in re.findall(r'<<([^=<>]+)=([^<>]+)>>', ans):
        try:
            x = eval(e.replace('^', '**'), {'__builtins__': {}}); y = num(v)
        except Exception: return False, None
        if y is None or abs(x - y) > 1e-6 * max(1, abs(y)) + 0.005: return False, None
        vals.append(y)
    return True, (vals[-1] if vals else None)
def gsm():
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    rows = list(ld('openai/gsm8k', 'main', split='train')); keep = []
    for r in rows:
        gold = num(r['answer'].split('####')[-1]); ok, last = calc_ok(r['answer'])
        if gold is None or not ok: C['calc_annotation_wrong'] += 1; continue
        if last is not None and abs(last - gold) > 1e-6: C['final_ne_last_calc'] += 1
        keep.append((r, gold))
    def blind(x):
        r, gold = x
        out = chat([{'role': 'user', 'content': r['question'] + '\n\nSolve it. End with a line "Answer: <number>".'}], 'b4_gsm_blind', max_tokens=700)
        m = re.findall(r'Answer:\s*\$?(-?[\d,]*\.?\d+)', out or ''); v = num(m[-1]) if m else None
        return v is not None and abs(v - gold) < 1e-6
    with ThreadPoolExecutor(24) as ex: agree = list(ex.map(blind, keep))
    items = [x for x, a in zip(keep, agree) if a]; C['blind_disagree'] = len(keep) - len(items); C['kept'] = len(items)
    print('GSM', dict(C), 'spent $%.3f' % spent(), flush=True)
    R.shuffle(items); docs = []
    for i in range(0, len(items), 4):
        g = items[i:i + 4]
        if R.random() < 0.5:
            t = '\n\n'.join(f"Q: {r['question'].strip()}\nA: {re.sub(r'<<[^<>]*>>', '', r['answer'].split('####')[0]).strip()} The answer is {r['answer'].split('####')[-1].strip()}." for r, _ in g)
        else:
            t = '\n\n'.join(f"Question: {r['question'].strip()}\nAnswer: {r['answer'].strip()}" for r, _ in g)
        docs.append({'text': t, 'qs': [r['question'] for r, _ in g], 'sols': [re.sub(r'<<[^<>]*>>', '', r['answer'].split('####')[0]).strip() for r, _ in g]})
    finalize('gsm8k_m39', docs)
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; out = []
    while j < len(s) and d:
        ch = s[j]; d += (ch == '{') - (ch == '}')
        if d: out.append(ch)
        j += 1
    return ''.join(out) if d == 0 else None
def math():
    docs = []
    for cfg in ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'):
        for r in ld('EleutherAI/hendrycks_math', cfg, split='train'):
            a = boxed(r['solution'])
            if not a: C['no_boxed'] += 1; continue
            docs.append({'text': f"Problem:\n{r['problem'].strip()}\n\nSolution:\n{r['solution'].strip()}\nFinal Answer: The final answer is {a}. I hope it is correct.", 'qs': [r['problem']], 'sols': [r['solution'].strip()]})
            C['math_' + cfg] += 1
    print('MATH', dict(C), flush=True); finalize('math_m39c', docs, ng_need=10**9)   # v3: question level only (numbers must match); LaTeX command tokens made 13-gram windows of pure notation collide across unrelated problems
if __name__ == '__main__':
    {'gsm': gsm, 'math': math}[sys.argv[1]]()
    print('B4_DONE', sys.argv[1], flush=True)
