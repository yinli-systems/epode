#!/usr/bin/env python3
"""Filters to apply to the EXISTING training domains on the trainer pods (run there by a session that may touch them;
single process, TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1, see feedback-no-cpu-builds-on-trainers).
  loop      drop a document with a 20-word span repeated >= 3 times (gen_reason 3.9%, crane_math 1.4%, flan 0.1% of
            raw docs; natural web well below 1%)
  hardcode  drop a code document whose function has >= 6 branches 'if/elif <expr> == <number>: return ...' (the
            HumanEval failure mode 'if n == 1: return ... if n == 2: return ...'); AST for Python, regex when the
            code does not parse; string dispatch ('if op == "+"') is not counted
usage: trainer_filters30.py ctl                   (controls on the eval pod: our HumanEval outputs vs canonical solutions)
       trainer_filters30.py scan <part glob>      (dry run on reels: counts only, writes nothing)"""
import sys, re, ast, json, glob, collections
def loop20(t):
    w = t.split()
    if len(w) < 60: return False
    c = collections.Counter(tuple(w[i:i + 20]) for i in range(0, len(w) - 19))
    return c.most_common(1)[0][1] >= 3
def _num(n):
    return (isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)) or \
           (isinstance(n, ast.UnaryOp) and isinstance(n.operand, ast.Constant) and isinstance(n.operand.value, (int, float)))
def _case(node):
    """an If whose test is <expr> == <number> and whose body is a single return"""
    t = node.test
    return (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and _num(t.comparators[0])
            and len(node.body) == 1 and isinstance(node.body[0], ast.Return))
def chain_len(tree):
    best = 0
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            best = max(best, sum(1 for node in ast.walk(fn) if isinstance(node, ast.If) and _case(node)))
    return best
CASE_RE = re.compile(r'^\s*(?:el)?if\s+[^\n:]+?==\s*-?\d+(?:\.\d+)?\s*:\s*\n?\s*return\b', re.M)
def hardcode(code):
    """>= 6 branches enumerating numeric input values (dispatch on strings is legitimate and not counted)"""
    try: return chain_len(ast.parse(code)) >= 6
    except SyntaxError:
        return len(CASE_RE.findall(code)) >= 6
def ctl():
    D = [json.loads(l) for l in open('/opt/t18/avg8q/res_avg_27000/gen/humaneval.samples.jsonl')]
    ours = can = 0; flagged = []
    for d in D:
        doc = d['doc'] if isinstance(d['doc'], dict) else json.loads(d['doc'])
        raw = (d['resps'] if not isinstance(d['resps'], str) else json.loads(d['resps']))[0][0]
        m = re.search(r'\n(class|def|#|if|print)', raw); body = raw[:m.start()] if m else raw
        if hardcode(doc['prompt'] + body): ours += 1; flagged.append(doc['task_id'])
        if hardcode(doc['prompt'] + doc['canonical_solution']): can += 1
    print(f'CONTROL hardcode: our HumanEval outputs flagged {ours}/164 {flagged[:20]}; canonical solutions flagged {can}/164')
    t = 'The extra chromosome is present in all cells of the body. ' * 6
    print('CONTROL loop20: looping text', loop20(t), '| normal paragraph', loop20(open('/opt/t18/weak/decon30.py').read()))
def scan(g):
    sys.path.insert(0, '/opt/keyframe-v12-20261106')
    import numpy as np
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); c = collections.Counter()
    for p in sorted(glob.glob(g)):
        a = np.fromfile(p, dtype=np.uint16); cut = np.where(a == 0)[0]
        for i in range(len(cut) - 1):
            if cut[i + 1] <= cut[i] + 1: continue
            t = tk.decode(a[cut[i] + 1:cut[i + 1]].tolist()); c['docs'] += 1
            if loop20(t): c['loop20'] += 1
            if 'def ' in t and hardcode(t): c['hardcode'] += 1
    print('SCAN', g, json.dumps(c))
if __name__ == '__main__':
    ctl() if sys.argv[1] == 'ctl' else scan(sys.argv[2])
