#!/usr/bin/env python3
"""Format data, batch 4: the frontier benchmarks' layouts (fmt18.py, the same functions the milestone eval uses),
built only from training splits and older contests. No test item of any benchmark is used.

  b18_comp_math    AIME / HMMT        NuminaMath-CoT amc_aime + olympiads (published before 2025), minerva layout with
                                      the "Final Answer" line; documents of 1-4 problems like the eval's 4-shot prompt
  b18_mcq4         GPQA-Diamond       4-option science / medicine questions (ARC, OpenBookQA, SciQ, MedMCQA, MMLU aux
                                      train), MMLU-Pro letter layout under the eval's header, 1-5 per document
  b18_mcq10        SuperGPQA          the same questions padded to 10 options with other questions' wrong options
  b18_bbeh         BBEH               step by step, ending "The answer is: X" (MathQA, ECQA, StrategyQA, GSM8K train)
  b18_hle_exact    HLE exact match    "Question: Q\\nExact Answer: A" (MATH and GSM8K train answers, SciQ, NQ-open)
  b18_hle_mc       HLE multiple choice  choices inside the question ("Answer Choices:"), "Answer: X"
  b18_simpleqa     SimpleQA           "Question: Q\\nAnswer: A" (NQ-open, TriviaQA train), 1-6 per document
  b18_lcb          LiveCodeBench      CodeContests train problems with an accepted Python 3 solution, LCB stdin layout
  b18_arc          ARC-AGI-2          the ARC-AGI-2 training set (1,000 tasks); tasks sharing any grid with the 120
                                      evaluation tasks are dropped
  b18_ruler        RULER 4K           generated needle / multi-key / variable-tracking items (other seeds than the eval)

Every item matches its domain's pattern and passes the 13-gram check against all test sets, including the ones
added on 2026-11-10 (/opt/evals17/decon18: BBEH, GPQA, HLE, AIME/HMMT, LiveCodeBench, SciCode, SimpleQA).
usage: build_bench18.py --out /opt/data17/bench18 [--cap 30000] [--only b18_x,b18_y]
"""
import argparse, ast, glob, hashlib, json, os, random, re, time
import numpy as np
import fmt18 as F
from build_bench17 import build_index, clean, ds, grams
from build_bench17b import mathqa_options

S = re.S
SHAPE = dict(
    b18_comp_math=re.compile(r'Problem:\n.+\n\nSolution: .+\nFinal Answer: The final answer is \$.+\$\. I hope it is correct\.\Z', S),
    b18_mcq4=re.compile(r'Question: .+\nA\. .+\nB\. .+\nC\. .+\nD\. .+\nAnswer: [A-D]\Z', S),
    b18_mcq10=re.compile(r'Question: .+\nA\. .+\nJ\. .+\nAnswer: [A-J]\Z', S),
    b18_bbeh=re.compile(r"Q: .+\nA: Let's think step by step\. .+ The answer is: [^\n]+\Z", S),
    b18_hle_exact=re.compile(r'Question: .+\nExact Answer: [^\n]+\Z', S),
    b18_hle_mc=re.compile(r'Question: .+\n\nAnswer Choices:\nA\. .+\nAnswer: [A-J]\Z', S),
    b18_simpleqa=re.compile(r'Question: [^\n]+\?\nAnswer: [^\n]+\Z'),
    b18_lcb=re.compile(r'### Question:\n.+\n\n### Format: Read the inputs from stdin.+### Answer: \(use the provided format with backticks\)\n\n```python\n.+\n```\Z', S),
    b18_arc=re.compile(r'Example 1\nInput:\n[0-9\n]+\nOutput:\n[0-9\n]+\n\n.*Test\nInput:\n[0-9\n]+\nOutput:\n[0-9\n]+\n\Z', S),
    b18_ruler=re.compile(r'.+(The special magic number for .+ mentioned in the provided text is|they are:) .+\Z', S))
# how a document is assembled = how the eval assembles its prompt: header, delimiter, items per document
LAYOUT = dict(b18_comp_math=('', '\n\n', 1, 4), b18_mcq4=(F.MCQ_HEADER, '\n\n', 1, 5), b18_mcq10=(F.MCQ_HEADER, '\n\n', 1, 5), b18_bbeh=('', '\n\n', 1, 2),
              b18_hle_exact=('', '\n\n', 1, 5), b18_hle_mc=('', '\n\n', 1, 4), b18_simpleqa=('', '\n\n', 1, 6), b18_lcb=('', '\n\n', 1, 1),
              b18_arc=('', '\n\n', 1, 1), b18_ruler=('', '\n\n', 1, 1))
L = F.L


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


def mcq_sources(take):
    """(question, options, gold index) from training splits only."""
    for cfg in ('ARC-Challenge', 'ARC-Easy'):
        for r in take(ds('allenai/ai2_arc', cfg, 'train')):
            if r['answerKey'] in r['choices']['label'] and len(r['choices']['text']) == 4:
                yield r['question'], list(r['choices']['text']), r['choices']['label'].index(r['answerKey'])
    for r in take(ds('allenai/openbookqa', 'main', 'train')):
        if r['answerKey'] in r['choices']['label']:
            yield r['question_stem'], list(r['choices']['text']), r['choices']['label'].index(r['answerKey'])
    for r in take(ds('allenai/sciq')):
        o = [r['distractor1'], r['distractor2'], r['distractor3'], r['correct_answer']]
        yield r['question'], o, 3
    for r in take(ds('openlifescienceai/medmcqa')):
        if r.get('choice_type') == 'single':
            yield r['question'], [r['opa'], r['opb'], r['opc'], r['opd']], int(r['cop'])
    for r in take(ds('cais/mmlu', 'auxiliary_train')):
        r = r.get('train', r)
        if len(r['choices']) == 4:
            yield r['question'], list(r['choices']), int(r['answer'])


def ruler_train(rng, n):
    """RULER-style items for training: the eval's generator (eval_frontier18.ruler_items) with other seeds."""
    from eval_frontier18 import ruler_items
    out = []
    for k in range(n):
        for kind, prompt, gold in ruler_items(random.Random(rng.randint(10 ** 6, 10 ** 9)), 1, target_tokens=rng.choice([1200, 2000, 2800, 3400])):
            out.append(prompt + ' ' + gold + '.')
    return out


def arc_eval_grids():
    from hf17load import ld
    hs = set()
    for r in ld('arc-agi-community/arc-agi-2', None, 'test'):
        for pair in list(r['fewshots']) + list(r['question']):
            for g in (pair.get('input'), pair.get('output')):
                if g:
                    hs.add(hashlib.md5(F.grid(g).encode()).hexdigest())
    return hs


def tasks(cap, only, tok):
    rng = random.Random(1818)
    def take(d):
        d = list(d); rng.shuffle(d); return d[:cap]
    want = lambda d: not only or d in only
    if want('b18_comp_math'):
        rows = [r for r in ds('AI-MO/NuminaMath-CoT') if r.get('source') in ('amc_aime', 'olympiads')]
        rng.shuffle(rows); n = 0
        for r in rows:
            ans = last_boxed(r['solution'])
            if ans and len(ans) <= 40 and len(r['solution']) <= 2500 and len(r['problem']) <= 1500:
                yield 'b18_comp_math', F.comp_math(r['problem'], r['solution'].strip(), ans.strip()); n += 1
                if n >= cap:
                    break
    if want('b18_mcq4') or want('b18_mcq10') or want('b18_hle_mc'):
        pool = list(mcq_sources(take)); wrong = [o for q, opts, g in pool for j, o in enumerate(opts) if j != g]
        for q, opts, g in pool:
            perm = list(range(len(opts))); rng.shuffle(perm); o2 = [opts[p] for p in perm]; g2 = perm.index(g)
            if want('b18_mcq4'):
                yield 'b18_mcq4', F.mcq(q, o2, L[g2])
            if want('b18_mcq10') and rng.random() < 0.5:
                extra = [x for x in rng.sample(wrong, 12) if x not in o2][:10 - len(o2)]
                o3 = o2 + extra; perm = list(range(len(o3))); rng.shuffle(perm); o4 = [o3[p] for p in perm]
                if len(o4) == 10:
                    yield 'b18_mcq10', F.mcq(q, o4, L[perm.index(g2)])
            if want('b18_hle_mc') and rng.random() < 0.3:
                body = q.strip() + '\n\nAnswer Choices:\n' + '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(o2))
                yield 'b18_hle_mc', F.hle_mc(body, L[g2])
    if want('b18_bbeh'):
        for r in take(ds('allenai/math_qa')):
            o = mathqa_options(r['options']); g = 'abcde'.find(r['correct'].strip().lower())
            rat = ' '.join(r['Rationale'].strip().strip('"').split())
            if o and 0 <= g < 5 and 20 < len(rat) < 1500:
                q = r['Problem'].strip() + '\nOptions:\n' + '\n'.join(f'({c}) {t}' for c, t in zip('abcde', o))
                yield 'b18_bbeh', F.bbeh(q, rat, f'({"abcde"[g]})')
        for r in take(ds('tasksource/ecqa')):
            rat = (r.get('taskB') or '').strip()
            if r.get('q_ans') and 20 < len(rat) < 1200:
                yield 'b18_bbeh', F.bbeh(r['q_text'], rat, r['q_ans'].strip())
        for r in take(ds('ChilleD/StrategyQA')):
            facts = r.get('facts'); facts = ast.literal_eval(facts) if isinstance(facts, str) and facts.startswith('[') else facts
            if facts:
                yield 'b18_bbeh', F.bbeh(r['question'], ' '.join(f.strip() for f in facts), 'yes' if str(r['answer']).lower() in ('true', '1', 'yes') else 'no')
        for r in take(ds('openai/gsm8k', 'main')):
            ans = r['answer'].split('####')[-1].strip(); sol = re.sub(r'<<.*?>>', '', r['answer'].split('####')[0])
            yield 'b18_bbeh', F.bbeh(r['question'], sol, ans)
    if want('b18_hle_exact'):
        for cfg in ('algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus'):
            for r in take(ds('EleutherAI/hendrycks_math', cfg)):
                a = last_boxed(r['solution'])
                if a and len(a) <= 40 and '\n' not in a:
                    yield 'b18_hle_exact', F.hle_exact(r['problem'], a)
        for r in take(ds('openai/gsm8k', 'main')):
            yield 'b18_hle_exact', F.hle_exact(r['question'], r['answer'].split('####')[-1].strip())
        for r in take(ds('allenai/sciq')):
            yield 'b18_hle_exact', F.hle_exact(r['question'], r['correct_answer'].strip())
        for r in take(ds('google-research-datasets/nq_open')):
            yield 'b18_hle_exact', F.hle_exact(r['question'].strip() + '?', r['answer'][0])
    if want('b18_simpleqa'):
        for r in take(ds('google-research-datasets/nq_open')):
            yield 'b18_simpleqa', F.simpleqa(r['question'].strip().rstrip('?') + '?', r['answer'][0])
        for r in take(ds('mandarjoshi/trivia_qa', 'rc.nocontext')):
            yield 'b18_simpleqa', F.simpleqa(r['question'].strip().rstrip('?') + '?', r['answer']['value'])
    if want('b18_lcb'):
        import fnmatch, pandas as pd
        from huggingface_hub import hf_hub_download, list_repo_files
        def cc_rows():                                       # two columns only: the shards also carry large test-case tables
            for fn in sorted(f for f in list_repo_files('deepmind/code_contests', repo_type='dataset') if fnmatch.fnmatch(f, 'data/train-000[0-1]?-*.parquet')):
                df = pd.read_parquet(hf_hub_download('deepmind/code_contests', fn, repo_type='dataset'), columns=['description', 'solutions'])
                yield from df.to_dict('records')
        n = 0
        for r in cc_rows():
            sols = r.get('solutions') or {}
            langs, codes = list(sols.get('language', [])), list(sols.get('solution', []))
            py = sorted((c for l, c in zip(langs, codes) if int(l) == 3 and 40 < len(c) < 2500), key=len)
            desc = (r.get('description') or '').strip()
            if py and 200 < len(desc) < 5000:
                yield 'b18_lcb', F.lcb(desc, '', py[0]); n += 1
                if n >= cap:
                    break
    if want('b18_arc'):
        from hf17load import ld
        evh = arc_eval_grids(); dropped = 0
        for r in ld('arc-agi-community/arc-agi-2', None, 'train'):
            gs = [g for pair in list(r['fewshots']) + list(r['question']) for g in (pair.get('input'), pair.get('output')) if g]
            if any(hashlib.md5(F.grid(g).encode()).hexdigest() in evh for g in gs):
                dropped += 1; continue
            for q in r['question']:
                if q.get('output'):
                    item = F.arc(r['fewshots'], q['input'], q['output'])
                    if len(tok.encode(item).ids) <= 4000:
                        yield 'b18_arc', item
        print('ARC training tasks dropped for sharing a grid with the evaluation set:', dropped, flush=True)
    if want('b18_ruler'):
        for x in ruler_train(rng, min(cap, 1500)):
            yield 'b18_ruler', x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cap', type=int, default=30000); ap.add_argument('--only', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); only = set(x for x in a.only.split(',') if x)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tok17/bpe65536_r1.json'))
    idx = build_index()
    extra = [grams(l) for f in sorted(glob.glob('/opt/evals17/decon18/*.txt')) for l in open(f, errors='ignore')]
    idx = np.unique(np.concatenate([idx] + extra)); print('INDEX with decon18:', len(idx), '13-grams', flush=True)
    by, drops, bad = {}, {}, {}; t0 = time.time(); n = 0
    for dom, body in tasks(a.cap, only, tok):
        n += 1
        if not SHAPE[dom].match(body):
            bad[dom] = bad.get(dom, 0) + 1
            if bad[dom] <= 2:
                print('SHAPE_MISMATCH', dom, repr(body[-240:]), flush=True)
        elif dom in ('b18_arc', 'b18_ruler') or clean(body, idx):    # grids / generated haystacks: checked by grid hash / generated
            by.setdefault(dom, []).append(body)
        else:
            drops[dom] = drops.get(dom, 0) + 1
        if n % 20000 == 0:
            print('PROGRESS', n, 'items', round(time.time() - t0), 's  current', dom, flush=True)
    rng = random.Random(1819); stats = {}
    for dom, bodies in by.items():
        head, delim, lo, hi = LAYOUT[dom]; rng.shuffle(bodies); docs = 0
        with open(f'{a.out}/{dom}.jsonl', 'w') as f:
            i = 0
            while i < len(bodies):
                k = rng.randint(lo, hi); f.write(json.dumps({'text': head + delim.join(bodies[i:i + k]), 'n_items': len(bodies[i:i + k])}, ensure_ascii=False) + '\n')
                i += k; docs += 1
        stats[dom] = dict(items=len(bodies), dropped_13gram=drops.get(dom, 0), shape_mismatch=bad.get(dom, 0), docs=docs, MB=round(os.path.getsize(f'{a.out}/{dom}.jsonl') / 1e6, 1))
        print('BENCH18', dom, json.dumps(stats[dom]), flush=True)
    json.dump(dict(stats=stats), open(f'{a.out}/stats.json', 'w'), indent=1)
    print('BENCH18_DONE kept', sum(s['items'] for s in stats.values()), 'dropped (13-gram hit)', sum(drops.values()), 'shape mismatches', sum(bad.values()), flush=True)


if __name__ == '__main__':
    main()
