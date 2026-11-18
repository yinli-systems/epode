"""Verification of teacher outputs with a reference: maths answers and code tests. Rows without a task pass through.
  gsm / math: the reply's final answer ("Final answer: X", else the last \\boxed{}) must equal the reference answer
              (GSM8K '#### n'; MATH / NuminaMath: the reference solution's last \\boxed{}) under math_verify; numeric
              fallback for plain numbers
  code:       the reply's ```python block is run against the KodCode pytest file in a fresh temp dir (python -I -m pytest,
              CPU / memory / file-size limits, 20 s wall clock); all tests must pass
Writes OUT with only verified rows (task rows that fail get "drop": reason, kept out of OUT) and a stats line.
Positive control (--control): the reference solutions themselves through the same path (maths: the reference solution as
the reply; code: KodCode's own passing solution) must verify at >= 97%.
usage: verify_gen.py IN.jsonl OUT.jsonl [--control]"""
import json, os, re, resource, subprocess, sys, tempfile
from multiprocessing import Pool


def last_boxed(s):
    i = s.rfind('\\boxed')
    if i < 0: return None
    j = s.find('{', i)
    if j < 0: return None
    d = 0
    for k in range(j, len(s)):
        d += s[k] == '{'; d -= s[k] == '}'
        if d == 0: return s[j + 1:k]
    return None


def final_answer(reply):
    m = [x for x in re.findall(r'(?:final answer|最终答案|答案)[ \t*]*[:：][ \t*]*(.*)', reply, re.I) if x.strip(' *$')]
    if m:
        a = m[-1].strip().strip('*').strip()
        b = last_boxed(a)
        return (b if b is not None else a).strip().rstrip('.。').strip('$ ').strip()
    b = last_boxed(reply)
    return b.strip() if b is not None else None


def num(s):
    try: return float(re.sub(r'[,\s$]|\\!', '', s).replace('\\%', '').rstrip('%'))
    except Exception: return None


def norm_ans(s):
    s = re.sub(r'\\(?:textbf|text|mathrm|mathbf|boxed)\{([^{}]*)\}', r'\1', s)
    s = s.replace('\\ ', ' ').replace('\\,', '').replace('\\!', '').replace('$', '').strip().rstrip('.。').strip()
    return s


def choice_letter(s):
    m = re.match(r'^\(?([A-E])\)?(?:$|[\s:：.)．、])', s.strip())
    return m.group(1) if m else None


def same_answer(pred, ref):
    if pred is None or ref is None: return False
    pred, ref = norm_ans(pred), norm_ans(ref)
    lp, lr = choice_letter(pred), choice_letter(ref)
    if lp and lr: return lp == lr                      # multiple choice: compare the letters
    if lr and not lp:                                  # reference "(C) 54": compare with its value as well
        ref = re.sub(r'^\(?[A-E]\)?[\s:：.)．、]*', '', ref).strip() or ref
    a, b = num(pred), num(ref)
    if a is not None and b is not None: return abs(a - b) <= 1e-6 * max(1, abs(b))
    try:
        from math_verify import parse, verify
        return bool(verify(parse('$' + ref + '$'), parse('$' + pred + '$')))
    except Exception:
        return pred.replace(' ', '') == ref.replace(' ', '')


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20)); os.setsid()


def run_tests(code, tests):
    with tempfile.TemporaryDirectory(prefix='vg_') as d:
        # KodCode tests run in the solution's namespace (helpers like `random` or the function itself are not imported):
        # the test file is the solution followed by the tests; `from solution import ...` still resolves to solution.py
        open(f'{d}/solution.py', 'w').write(code); open(f'{d}/test_solution.py', 'w').write(code + '\n\n' + tests)
        try:
            p = subprocess.run([sys.executable, '-I', '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider', 'test_solution.py'], cwd=d,
                               capture_output=True, text=True, timeout=20, preexec_fn=limits, env={'PATH': '/usr/bin:/bin', 'HOME': d})
            return p.returncode == 0, p.stdout[-300:]
        except subprocess.TimeoutExpired:
            return False, 'timeout'


def check(line):
    r = json.loads(line)
    if r.get('drop'): return r
    t = r.get('task'); last = r['messages'][-1]['content'] if r.get('messages') else ''
    if r.get('_control'): last = r['_control']
    if t == 'gsm':
        ok = same_answer(final_answer(last), r['ref'])
    elif t == 'math':
        ok = same_answer(final_answer(last), last_boxed(r['ref']))
    elif t == 'code':
        blocks = re.findall(r'```(?:python|py)?\n(.*?)```', last, re.S)
        ok = bool(blocks) and run_tests(blocks[-1] if len(blocks) == 1 else max(blocks, key=len), r['ref'])[0]
    else:
        return r
    if not ok: r['drop'] = 'verify_fail'
    return r


def main():
    inp, out = sys.argv[1:3]; control = '--control' in sys.argv
    lines = [l for l in open(inp, encoding='utf-8').read().split('\n') if l.strip()]   # not splitlines(): replies contain U+2028 etc.
    if control:                                     # references through the same path
        L = []
        for l in lines:
            r = json.loads(l)
            if r.get('task') in ('gsm', 'math'):
                r['_control'] = ('Final answer: ' + r['ref']) if r['task'] == 'gsm' else r['ref']; r['messages'] = r['messages'][:1] + [{'role': 'assistant', 'content': ''}]
            elif r.get('task') == 'code' and r.get('control_solution'):
                r['_control'] = '```python\n' + r['control_solution'] + '\n```'; r['messages'] = r['messages'][:1] + [{'role': 'assistant', 'content': ''}]
            else: continue
            L.append(json.dumps(r, ensure_ascii=False))
        lines = L
    with Pool(int(os.environ.get("CHAT17_WORKERS", "48"))) as p:
        res = list(p.imap(check, lines, chunksize=8))
    st = {}
    with open(out, 'w') as f:
        for r in res:
            k = r.get('task') or 'none'; s = st.setdefault(k, [0, 0]); s[1] += 1
            if not r.get('drop'):
                s[0] += 1; r.pop('_control', None); f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('VERIFY', 'CONTROL' if control else '', json.dumps({k: dict(kept=v[0], n=v[1], rate=round(v[0] / max(1, v[1]), 4)) for k, v in st.items()}), flush=True)


if __name__ == '__main__':
    main()
