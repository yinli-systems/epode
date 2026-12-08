#!/usr/bin/env python3
"""Checks build_bench17c's templates against what lm-eval feeds the model (fmt_dump17c.py output, kept on the pod).

  exact       gsm8k, triviaqa, nq_open, mbpp: lm-eval draws its few-shot examples from the train / prompt split, so each
              one must be byte-identical to our rendering of the same row, and description + delimiter + examples must
              rebuild lm-eval's context up to the final question
  round trip  cruxeval_output / cruxeval_input: lm-eval's own examples are parsed and rendered again with our template
  reference   minerva_math (lm-eval cannot build it in this venv): one of lm-eval's four fixed examples, copied from
              lm_eval/tasks/minerva_math/utils.py
  shape       gsm8k_cot: lm-eval's eight fixed examples match the pattern every one of our items is checked against
  stops       the stop strings lm-eval uses are the ones the docstring of build_bench17c.py lists
usage: fmt_check17c.py [/opt/data17/fmt_dump17c.json]        exit code = number of failed checks
"""
import json, re, sys
import build_bench17c as B
from build_bench17 import ds

D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '/opt/data17/fmt_dump17c.json'))
fails = 0


def ok(name, cond, msg=''):
    global fails
    print(('PASS ' if cond else 'FAIL ') + name + ((' | ' + msg) if msg else ''), flush=True); fails += not cond


def exact(task, dom, cands, query_start):
    c = D[task]; ctx = c['context']; desc, delim = B.LAYOUT[dom]
    hits = sorted({(ctx.find(x), x) for x in cands if x and x in ctx}); blocks = []
    for pos, x in hits:                                     # keep the longest rendering at each place, none inside another
        if blocks and pos < blocks[-1][0] + len(blocks[-1][1]):
            if pos == blocks[-1][0] and len(x) > len(blocks[-1][1]):
                blocks[-1] = (pos, x)
            continue
        blocks.append((pos, x))
    rebuilt = desc + delim.join(x for _, x in blocks) + delim
    good = len(blocks) == c['num_fewshot'] and ctx.startswith(rebuilt) and ctx[len(rebuilt):].startswith(query_start)
    ok(f'{task}: {len(blocks)}/{c["num_fewshot"]} few-shot examples byte-identical, description + delimiter rebuild the context', good,
       '' if good else 'context starts ' + repr(ctx[:160]) + ' rebuilt ' + repr(rebuilt[:160]))
    ok(f'{task}: every example matches the item pattern', all(B.SHAPE[dom].match(x) for _, x in blocks))
    return [x for _, x in blocks]


train = list(ds('openai/gsm8k', 'main'))
exact('gsm8k', 'b17c_gsm8k_native', [B.fmt_gsm8k_native(r) for r in train], 'Question: ')
tq = list(ds('mandarjoshi/trivia_qa', 'rc.nocontext'))
val, ali = {B.fmt_triviaqa(r) for r in tq}, {B.fmt_triviaqa(r, alias=True) for r in tq}
got = exact('triviaqa', 'b17c_triviaqa', val | ali, 'Question: ')
print('     triviaqa few-shot answers: %d are answer.value, %d are answer.aliases[0]' % (sum(x in val for x in got), sum(x in ali for x in got)))
exact('nq_open', 'b17c_nq', [B.fmt_nq(r) for r in ds('google-research-datasets/nq_open')], 'Q: ')
exact('mbpp', 'b17c_mbpp', [B.fmt_mbpp(r) for r in ds('google-research-datasets/mbpp', 'full', 'prompt')], 'You are an expert Python programmer')

for task, dom, desc, pat, fmt in (
        ('cruxeval_output', 'b17c_crux_out', B.CRUX_OUT_DESC, r'\[PYTHON\]\n(.+)\nassert f\((.*)\) == \?\?\n\[/PYTHON\] \n\[ANSWER\]\nassert f\((.*)\) == (.+)\n\[/ANSWER\]\Z', lambda m: B.fmt_crux_out(m[1], m[2], m[4])),
        ('cruxeval_input', 'b17c_crux_in', B.CRUX_IN_DESC, r'\[PYTHON\]\n(.+)\nassert f\(\?\?\) == (.+)\n\[/PYTHON\] \n\[ANSWER\]\nassert f\((.*)\) == (.+)\n\[/ANSWER\]\Z', lambda m: B.fmt_crux_in(m[1], m[3], m[2]))):
    c = D[task]; ctx = c['context']
    ok(f'{task}: description identical', c['description'] == desc and ctx.startswith(desc))
    parts = ctx[len(desc):].split('\n\n[PYTHON]\n'); blocks = [parts[0]] + ['[PYTHON]\n' + x for x in parts[1:-1]]
    rt = [(lambda m: bool(m) and fmt(m) == b)(re.match(pat, b, re.S)) for b in blocks]
    ok(f'{task}: {sum(rt)}/{c["num_fewshot"]} lm-eval examples round-trip through our template', len(blocks) == c['num_fewshot'] and all(rt), repr(blocks[0][:200]) if not all(rt) else '')
    ok(f'{task}: delimiter and examples match the item pattern', B.LAYOUT[dom][1] == c['fewshot_delimiter'] and all(B.SHAPE[dom].match(b) for b in blocks))

c = D['gsm8k_cot']; blocks = c['context'].split('\n\n')
ok('gsm8k_cot: 8 fixed examples match our item pattern, last block is the question', len(blocks) == 9 and all(B.SHAPE['b17c_gsm8k_cot'].match(b) for b in blocks[:8]) and blocks[8].startswith('Q: ') and blocks[8].endswith('\nA:'))
mine = B.fmt_gsm8k_cot(train[0])
ok('gsm8k_cot: our rendering of a train row matches the pattern and has no <<calc>> marks', bool(B.SHAPE['b17c_gsm8k_cot'].match(mine)) and '<<' not in mine and '####' not in mine, repr(mine[-120:]))

ref = ("Problem:\nIf $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$\n\nSolution: "
       "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct.")
mine = B.fmt_minerva(dict(problem="If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
                          solution="We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$"))
ok('minerva_math: our rendering of lm-eval\'s fixed example 2 is byte-identical to lm-eval\'s', mine == ref, repr(mine[-90:]))

c = D['drop_0shot']; rows = list(ds('ucinlp/drop'))[:400]; mine = [x for x in (B.fmt_drop(r) for r in rows) if x]
ok('drop: lm-eval asks "passage question" with nothing after the question and stops at "."',
   c['target_delimiter'] == '' and c['context'].rstrip() == c['context'] and c['context'].endswith('?') and c['until'] == ['.'])
ok('drop: our items are "passage question" + answer + "." (%d of 400 rows usable)' % len(mine),
   len(mine) > 100 and all(B.SHAPE['b17c_drop'].match(x) for x in mine) and all(x.startswith(r['passage'] + ' ' + r['question'].rstrip()) for x, r in zip(mine, [r for r in rows if B.fmt_drop(r)])))

want = dict(gsm8k='Question:', gsm8k_cot='Q:', mbpp='[DONE]', mbpp_plus='[DONE]', triviaqa='\n', nq_open='\n', cruxeval_output='[/ANSWER]', cruxeval_input='[/ANSWER]')
ok('stop strings as documented', all(w in (D[t]['until'] or []) for t, w in want.items()), str({t: D[t]['until'] for t in want}))
ok('mbpp_plus uses the mbpp layout', D['mbpp_plus']['context'].startswith('You are an expert Python programmer, and here is your task: ') and '[BEGIN]\n' in D['mbpp_plus']['context']
   and D['mbpp_plus']['fewshot_delimiter'] == '\n\n' and D['mbpp_plus']['target_delimiter'] == D['mbpp']['target_delimiter'] == '')
ok('humaneval is 0-shot on the raw prompt', D['humaneval']['num_fewshot'] == 0 and D['humaneval']['description'] == '' and D['humaneval']['until'] == ['\nclass', '\ndef', '\n#', '\nif', '\nprint'])
print('FMT_CHECK17C_DONE fails:', fails, flush=True)
sys.exit(fails)
