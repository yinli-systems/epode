#!/usr/bin/env python3
"""Format data, batch 3: code, math and short-answer benchmarks in the EXACT prompt layout lm-eval 0.4.13 scores.

Audit of 2026-11-10 (reports/format_audit17.md): the earlier b17_* sets taught each task, but not always the layout the
scorer reads. Each document here is what a few-shot prompt looks like: the task's description (if it has one), then 1-6
solved examples joined by the task's own delimiter, with lm-eval's doc_to_text + target_delimiter + doc_to_target.
fmt_check17c.py compares these templates with the contexts lm-eval renders (fmt_dump17c.py).

  b17c_gsm8k_native  gsm8k (5-shot, stop "Question:")       "Question: Q\\nAnswer: <train solution with <<calc>> and #### N>"
  b17c_gsm8k_cot     gsm8k_cot (8-shot, stop "Q:")           "Q: Q\\nA: <solution in one paragraph> The answer is N."
  b17c_math_minerva  minerva_math (4-shot, stop "Problem:")  "Problem:\\nP\\n\\nSolution: S\\nFinal Answer: The final answer is $X$.
                                                              I hope it is correct."  (the scorer reads the answer from that sentence)
  b17c_mbpp          mbpp / mbpp_plus (3-shot, stop [DONE])  "You are an expert Python programmer ... [BEGIN]\\ncode\\n[DONE]"
  b17c_crux_out      cruxeval_output (2-shot)                lm-eval's description, function named f,
                                                              "[PYTHON]\\ncode\\nassert f(in) == ??\\n[/PYTHON] \\n[ANSWER]\\nassert f(in) == out\\n[/ANSWER]"
  b17c_crux_in       cruxeval_input (2-shot)                 same with "assert f(??) == out" in the question
  b17c_drop          drop (0-shot, stop ".")                 "passage question" + answer + "." with no separator before the answer
                                                              (lm-eval's few-shot answers are broken: it prints the field names)
  b17c_triviaqa      triviaqa (5-shot, stop newline . ,)     "Question: Q?\\nAnswer: A"   (lm-eval always appends "?")
  b17c_nq            nq_open (5-shot, stop newline . ,)      "Answer these questions:\\n\\n" + "Q: Q?\\nA: A" joined by ONE newline

Sources are train / validation / prompt splits only. MBPP: 154 of the 378 MBPP+ problems are NOT in MBPP's test split
(108 train, 39 validation, 7 prompt); every MBPP problem whose id is in MBPP+ is excluded here, so b17c_mbpp and
b17c_crux_* replace b17_mbpp, b17_crux and bench_mbpp, which contain them. Every item is also checked against the
13-gram index of all test sets (build_bench17.clean), and every item must match its task's SHAPE or the build stops.
usage: build_bench17c.py --out /opt/data17/bench17c [--cap 40000]
"""
import argparse, ast, json, os, random, re, time
from build_bench17 import build_index, clean, ds

CRUX_OUT_DESC = ("You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal "
                 "(no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, "
                 "even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the "
                 "correct output in [ANSWER] and [/ANSWER] tags, following the examples.\n")
CRUX_IN_DESC = ("You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads "
                "to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the "
                "assertion with one such input that will produce the output when executing the function.\n")
MATH_CFGS = ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus')
# domain -> (description, few-shot delimiter)
LAYOUT = dict(b17c_gsm8k_native=('', '\n\n'), b17c_gsm8k_cot=('', '\n\n'), b17c_math_minerva=('', '\n\n'), b17c_mbpp=('', '\n\n'),
              b17c_crux_out=(CRUX_OUT_DESC, '\n\n'), b17c_crux_in=(CRUX_IN_DESC, '\n\n'), b17c_drop=('', '\n\n'), b17c_triviaqa=('', '\n\n'),
              b17c_nq=('Answer these questions:\n\n', '\n'))
S = re.S
SHAPE = dict(
    b17c_gsm8k_native=re.compile(r'Question: .+\nAnswer: .+\n#### -?[\d,.]+\Z', S),
    b17c_gsm8k_cot=re.compile(r'Q: .+\nA: [^\n]+ The answer is -?[\d,.]*\d\.\Z', S),
    b17c_math_minerva=re.compile(r'Problem:\n.+\n\nSolution: .+\nFinal Answer: The final answer is \$.+\$\. I hope it is correct\.\Z', S),
    b17c_mbpp=re.compile(r'You are an expert Python programmer, and here is your task: .+ Your code should pass these tests:\n\n[^\n]+\n[^\n]+\n[^\n]+\n\[BEGIN\]\n.+\n\[DONE\]\Z', S),
    b17c_crux_out=re.compile(r'\[PYTHON\]\n.+\nassert f\(.*\) == \?\?\n\[/PYTHON\] \n\[ANSWER\]\nassert f\(.*\) == .+\n\[/ANSWER\]\Z', S),
    b17c_crux_in=re.compile(r'\[PYTHON\]\n.+\nassert f\(\?\?\) == .+\n\[/PYTHON\] \n\[ANSWER\]\nassert f\(.*\) == .+\n\[/ANSWER\]\Z', S),
    b17c_drop=re.compile(r'.+ [^\n]+\?[^\n?]+\.\Z', S),
    b17c_triviaqa=re.compile(r'Question: [^\n]+\?\nAnswer: [^\n]+\Z'),
    b17c_nq=re.compile(r'Q: [^\n]+\?\nA: [^\n]+\Z'))


def last_boxed(s):
    i = max(s.rfind('\\boxed{'), s.rfind('\\fbox{'))
    if i < 0:
        return None
    j = s.index('{', i); depth = 0
    for k in range(j, len(s)):
        depth += s[k] == '{'; depth -= s[k] == '}'
        if depth == 0:
            return s[j + 1:k]
    return None


# ----------------------------------------------------------------- one solved example per task, exactly as lm-eval lays it out
def fmt_gsm8k_native(r):
    return f"Question: {r['question']}\nAnswer: {r['answer']}"


def fmt_gsm8k_cot(r):
    ans = r['answer'].split('####')[-1].strip()
    para = ' '.join(l.strip() for l in re.sub(r'<<.*?>>', '', r['answer'].split('####')[0]).strip().split('\n') if l.strip())
    return f"Q: {r['question']}\nA: {para} The answer is {ans}."


def fmt_minerva(r):
    x = last_boxed(r['solution'])
    if not x or len(x) >= 120:
        return None
    return f"Problem:\n{r['problem']}\n\nSolution: {r['solution']}\nFinal Answer: The final answer is ${x}$. I hope it is correct."


def fmt_mbpp(r):
    if len(r['test_list']) < 3:
        return None
    return (f"You are an expert Python programmer, and here is your task: {r['text']} Your code should pass these tests:\n\n"
            f"{r['test_list'][0]}\n{r['test_list'][1]}\n{r['test_list'][2]}\n[BEGIN]\n{r['code']}\n[DONE]")


def fmt_crux_out(code, inp, out):
    return f"[PYTHON]\n{code}\nassert f({inp}) == ??\n[/PYTHON] \n[ANSWER]\nassert f({inp}) == {out}\n[/ANSWER]"


def fmt_crux_in(code, inp, out):
    return f"[PYTHON]\n{code}\nassert f(??) == {out}\n[/PYTHON] \n[ANSWER]\nassert f({inp}) == {out}\n[/ANSWER]"


def fmt_drop(r):
    sp = list(dict.fromkeys(r['answers_spans']['spans']))
    if not sp or not r['question'].rstrip().endswith('?') or any('.' in x or '\n' in x or '?' in x for x in sp):
        return None                                      # the scorer cuts the answer at the first "."
    return f"{r['passage']} {r['question'].rstrip()}{', '.join(sp)}."


def fmt_triviaqa(r, alias=False):
    a = r['answer']['aliases'][0] if alias and r['answer'].get('aliases') else r['answer']['value']
    return f"Question: {r['question']}?\nAnswer: {a}"


def fmt_nq(r):
    return f"Q: {r['question']}?\nA: {r['answer'][0]}"


def crux_cases(r):
    """(code with the function renamed to f, input, output) for every 'assert name(args) == literal' test of a one-function MBPP solution."""
    code = r['code'].replace('\r\n', '\n').strip()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1 or any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body):
        return
    name = fns[0].name; code_f = re.sub(r'\b%s\b' % re.escape(name), 'f', code)
    for t in r['test_list']:
        m = re.match(r'^\s*assert\s+%s\((.*)\)\s*==\s*(.+?)\s*$' % re.escape(name), t)
        if m and '==' not in m.group(1) and len(m.group(2)) < 200:
            yield code_f, m.group(1), m.group(2)


def mbpp_plus_ids():
    return {int(str(r['task_id']).split('/')[-1]) for r in ds('evalplus/mbppplus', None, 'test')}


def tasks(cap):
    """yield (domain, item text)"""
    rng = random.Random(1719)
    def take(d):
        d = list(d); rng.shuffle(d); return d[:cap]
    for r in take(ds('openai/gsm8k', 'main')):
        yield 'b17c_gsm8k_native', fmt_gsm8k_native(r)
        yield 'b17c_gsm8k_cot', fmt_gsm8k_cot(r)
    for cfg in MATH_CFGS:
        for r in take(ds('EleutherAI/hendrycks_math', cfg)):
            yield 'b17c_math_minerva', fmt_minerva(r)
    plus = mbpp_plus_ids(); kept = dropped = 0
    assert len(plus) > 300, 'MBPP+ ids did not load: refusing to write MBPP format data'
    for split in ('train', 'validation', 'prompt'):
        for r in ds('google-research-datasets/mbpp', 'full', split):
            if int(r['task_id']) in plus:
                dropped += 1; continue
            kept += 1
            yield 'b17c_mbpp', fmt_mbpp(r)
            for code_f, inp, out in crux_cases(r):
                yield 'b17c_crux_out', fmt_crux_out(code_f, inp, out)
                yield 'b17c_crux_in', fmt_crux_in(code_f, inp, out)
    print('MBPP problems kept', kept, 'excluded because they are in MBPP+', dropped, flush=True)
    for r in take(ds('ucinlp/drop')):
        yield 'b17c_drop', fmt_drop(r)
    for r in take(ds('mandarjoshi/trivia_qa', 'rc.nocontext')):
        yield 'b17c_triviaqa', fmt_triviaqa(r, alias=rng.random() < 0.3)
    for r in take(ds('google-research-datasets/nq_open')):
        yield 'b17c_nq', fmt_nq(r)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cap', type=int, default=40000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = build_index(); rng = random.Random(1717)
    by, drops, skipped, bad = {}, {}, {}, {}; t0 = time.time(); n = 0
    for dom, body in tasks(a.cap):
        n += 1
        if body is None:
            skipped[dom] = skipped.get(dom, 0) + 1
        elif not SHAPE[dom].match(body):
            bad[dom] = bad.get(dom, 0) + 1
            if bad[dom] <= 2:
                print('SHAPE_MISMATCH', dom, repr(body[-300:]), flush=True)
        elif clean(body, idx):
            by.setdefault(dom, []).append(body)
        else:
            drops[dom] = drops.get(dom, 0) + 1
        if n % 20000 == 0:
            print('PROGRESS', n, 'items', round(time.time() - t0), 's  current', dom, flush=True)
    stats = {}
    for dom, bodies in by.items():
        desc, delim = LAYOUT[dom]; rng.shuffle(bodies); docs = 0
        with open(f'{a.out}/{dom}.jsonl', 'w') as f:
            i = 0
            while i < len(bodies):
                k = rng.randint(1, 6); f.write(json.dumps({'text': desc + delim.join(bodies[i:i + k]), 'n_items': len(bodies[i:i + k])}, ensure_ascii=False) + '\n')
                i += k; docs += 1
        stats[dom] = dict(items=len(bodies), dropped_13gram=drops.get(dom, 0), skipped=skipped.get(dom, 0), shape_mismatch=bad.get(dom, 0), docs=docs,
                          MB=round(os.path.getsize(f'{a.out}/{dom}.jsonl') / 1e6, 1))
        print('BENCH17C', dom, json.dumps(stats[dom]), flush=True)
    json.dump(dict(stats=stats), open(f'{a.out}/stats.json', 'w'), indent=1)
    print('BENCH17C_DONE kept', sum(s['items'] for s in stats.values()), 'dropped (13-gram hit)', sum(drops.values()), 'shape mismatches', sum(bad.values()), flush=True)


if __name__ == '__main__':
    main()
