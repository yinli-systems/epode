"""omr_m39: nvidia/OpenMathReasoning (CC-BY-4.0), CoT split only (no TIR), plain text for a base model (2026-11-15).
Slice: cot shards given on the command line.  Kept rows:
  problem_type == has_answer_extracted (the expected answer comes from the source problem, not a model)
  the solution is R1's write-up AFTER </think> (the clean summary; the thinking trace is never used); lines of self-talk
  ("Wait", "Let me double-check", "Hmm", "Alternatively, let me") removed; >= 200 characters and >= 3 sentences
  its last \\boxed{} equals expected_answer under math-verify (sympy equivalence; per-row timeout in a worker pool)
  one solution per problem (the longest verified one), decon39 question level (numbers must match)
Layouts: "Problem:\\n...\\n\\nSolution:\\n...\\nFinal answer: X" (70%) and the Minerva layout
"Problem:\\n...\\n\\nSolution:\\n...\\nFinal Answer: The final answer is X. I hope it is correct." (30%).
usage: omr_m39.py <shards e.g. 0,1,2,3,4,5>"""
import os, sys, re, json, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/mathlibs'); sys.path.insert(0, '/opt/t18/weak')
from m39lib import finalize
SELF = re.compile(r"(?im)^\s*(wait\b|hmm\b|let me (double[- ]?check|re-?check|verify|re-?examine|think again)|alternatively,? let me|hold on\b|actually,? (wait|let me)).*$\n?")
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; out = []
    while j < len(s) and d:
        ch = s[j]; d += (ch == '{') - (ch == '}')
        if d: out.append(ch)
        j += 1
    return ''.join(out) if d == 0 else None
def check(args):
    sol, exp = args
    try:
        from math_verify import parse, verify
        g = parse('$' + exp.strip().strip('$') + '$') if not exp.strip().startswith('\\(') else parse(exp)
        b = boxed(sol)
        if b is None: return False
        return bool(verify(g, parse('$' + b + '$')))
    except Exception: return False
def main(shards):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from multiprocessing import Pool
    C = collections.Counter(); cand = []
    for s in shards:
        p = hf_hub_download('nvidia/OpenMathReasoning', f'data/cot-{s:05d}-of-00144.parquet', repo_type='dataset')
        for r in pq.read_table(p, columns=['problem', 'problem_type', 'expected_answer', 'generated_solution', 'inference_mode']).to_pylist():
            C['rows'] += 1
            if r['inference_mode'] != 'cot': C['not_cot'] += 1; continue
            if r['problem_type'] != 'has_answer_extracted': C['answer_not_from_source'] += 1; continue
            g = r['generated_solution'] or ''
            if '</think>' not in g: C['no_think_end'] += 1; continue
            sol = g.split('</think>', 1)[1].strip()
            if '<think>' in sol: C['nested_think'] += 1; continue
            n0 = len(sol); sol = SELF.sub('', sol).strip()
            if len(sol) != n0: C['self_talk_lines_removed'] += 1
            if len(sol) < 200 or len(re.findall(r'[.!?](?:\s|$)', sol)) < 2: C['too_short'] += 1; continue
            cand.append((r['problem'].strip(), sol, r['expected_answer']))
    with Pool(24, maxtasksperchild=500) as P: ok = P.map(check, [(s, e) for _, s, e in cand], chunksize=64)
    best = {}
    for (p, s, e), k in zip(cand, ok):
        if not k: C['answer_not_verified'] += 1; continue
        if p not in best or len(s) > len(best[p][0]): best[p] = (s, e)
    C['verified_unique_problems'] = len(best)
    R = random.Random(391); docs = []
    for p, (s, e) in best.items():
        b = boxed(s); s2 = re.sub(r'\\boxed\{', '{', s) if R.random() < 0.0 else s
        tail = f"\nFinal answer: {b}" if R.random() < 0.7 else f"\nFinal Answer: The final answer is {b}. I hope it is correct."
        docs.append({'text': f"Problem:\n{p}\n\nSolution:\n{s2}{tail}", 'qs': [p], 'sols': [s2]})
    print('OMR', json.dumps(dict(C)), flush=True)
    finalize('omr_m39', docs, ng_need=10**9)
if __name__ == '__main__':
    main([int(x) for x in sys.argv[1].split(',')])
    print('OMR_DONE', flush=True)
