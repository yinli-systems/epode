#!/usr/bin/env python3
"""Python functions in the HumanEval completion format: plain source, a signature, a docstring, then the body.

HumanEval gives the model a signature and docstring and scores the body it writes. The first mid-training mix taught
answers inside ```python blocks after "Answer:" (MBPP, instruction data), and HumanEval fell while MBPP rose. This
builds the other format from permissive sources:
  nvidia/OpenCodeInstruct (CC-BY-4.0): solutions whose unit tests all passed (average_test_score 1.0), code taken out
      of its markdown block, kept only if it defines a top-level function with a docstring;
  bigcode/self-oss-instruct-sc2-exec-filter-50k (ODC-BY): the seed functions, real code with docstrings from The Stack.
Each function is checked against the 13-gram eval index (HumanEval and MBPP prompts are in it) and deduplicated.
Writes code_he.  usage: build_code14.py --out /opt/data14/reels --table T --tokenizer J [--max-oci 600000]
"""
import argparse, ast, json, os, re
import build_reels_v12 as B
import build_bench14 as BB

BLOCK = re.compile(r'```(?:python|py)?\s*\n(.*?)```', re.S)


def has_doc_function(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.FunctionDef) and ast.get_docstring(n) for n in tree.body)


def clean(code):
    code = code.strip('\n')
    lines = [l for l in code.split('\n') if not l.lstrip().startswith(('print(', 'assert '))]   # no demo calls or tests
    while lines and not lines[-1].strip():
        lines.pop()
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--max-oci', type=int, default=600000)
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    st = dict(tokens=0, bytes=0, docs=0, items=0, failed_tests=0, no_doc_function=0, eval_13gram=0, duplicate=0)
    os.makedirs(f'{a.out}/code_he', exist_ok=True)
    stream, texts, seen = open(f'{a.out}/code_he/code.u16.tmp', 'wb'), [], set()

    def add(code):
        if not has_doc_function(code):
            st['no_doc_function'] += 1; return
        code = clean(code)
        if B.contaminated(code):
            st['eval_13gram'] += 1; return
        h = B.doc_hash(code)
        if h in seen:
            st['duplicate'] += 1; return
        seen.add(h); texts.append(code)
        if len(texts) >= 256:
            B.flush(texts, stream, [], st)

    for r in BB.parquet('bigcode/self-oss-instruct-sc2-exec-filter-50k', 'default', 'train'):
        st['items'] += 1; add(r['seed'])
    print('SC2_DONE', json.dumps(st), flush=True)
    kept = 0
    for r in BB.parquet('nvidia/OpenCodeInstruct', 'train', 'train'):
        if kept >= a.max_oci:
            break
        st['items'] += 1
        if float(r['average_test_score'] or 0) < 1.0:
            st['failed_tests'] += 1; continue
        m = BLOCK.search(r['output'] or '')
        if not m:
            st['no_doc_function'] += 1; continue
        n = st['docs'] + len(texts); add(m.group(1)); kept += (st['docs'] + len(texts)) > n
    B.flush(texts, stream, [], st); stream.close()
    os.replace(f'{a.out}/code_he/code.u16.tmp', f'{a.out}/code_he/code.u16')
    print('CODE', json.dumps(st), flush=True)
    print('CODE_DONE', flush=True)
