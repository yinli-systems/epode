# SimpleQA with the official LLM-judge grading (2026-11-14: graded by DeepSeek through its API).
#   gen    v_eq3 answers all 4,326 SimpleQA questions with the exact prompt of eval_frontier18.py (5 TriviaQA shots,
#          greedy, 24 tokens, stop at newline); writes preds.jsonl (needs the GPU)
#   grade  OpenAI simple-evals GRADER_TEMPLATE (read as text from the official repo, not executed), judge deepseek-chat
#          at temperature 0, A = CORRECT / B = INCORRECT / C = NOT_ATTEMPTED; official metrics: correct, not attempted,
#          correct given attempted, F1 (harmonic mean of the last two). The key is read from /opt/t18/secrets/deepseek.key
#          (never printed or logged).
#   control  the same judge on 100 items with the gold answer (must read ~100% CORRECT), a gold answer from another
#          question (mostly INCORRECT) and "I don't know." (NOT_ATTEMPTED)
# usage: simpleqa_ds.py gen --ckpt X --out DIR | control --out DIR | grade --out DIR
import json, os, re, sys, time, urllib.request, concurrent.futures as cf
R = '/opt/keyframe-v12-20261106'; sys.path.insert(0, R); sys.path.insert(0, R + '/hf17')
mode = sys.argv[1]; args = dict(zip(sys.argv[2::2], sys.argv[3::2])); O = args['--out']; os.makedirs(O, exist_ok=True)
import eval_frontier18 as E
rows = E.raw('simpleqa'); bad = E.flagged().get('simpleqa', set())

def template():
    p = O + '/simpleqa_eval.py'
    if not os.path.exists(p):
        urllib.request.urlretrieve('https://raw.githubusercontent.com/openai/simple-evals/main/simpleqa_eval.py', p)
    src = open(p).read(); m = re.search(r'GRADER_TEMPLATE = """(.*?)"""', src, re.S)
    assert m and '{question}' in m.group(1) and '{target}' in m.group(1) and '{predicted_answer}' in m.group(1)
    return m.group(1)

def judge(prompts):
    key = open('/opt/t18/secrets/deepseek.key').read().strip()
    def one(pr):
        body = json.dumps(dict(model='deepseek-chat', temperature=0, max_tokens=8, messages=[dict(role='user', content=pr)])).encode()
        for k in range(6):
            try:
                req = urllib.request.Request('https://api.deepseek.com/chat/completions', body,
                                             {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
                txt = json.load(urllib.request.urlopen(req, timeout=60))['choices'][0]['message']['content']
                m = re.search(r'(A|B|C)', txt)
                return m.group(0) if m else 'C'
            except Exception as e:
                time.sleep(2 * (k + 1))
        return 'ERR'
    with cf.ThreadPoolExecutor(16) as ex:
        return list(ex.map(one, prompts))

def metrics(grades, idx):
    n = len(grades); c = grades.count('A') / n; na = grades.count('C') / n
    cga = c / max(1e-9, 1 - na); f1 = 2 * cga * c / max(1e-9, cga + c)
    return dict(n=n, correct=round(100 * c, 2), incorrect=round(100 * grades.count('B') / n, 2), not_attempted=round(100 * na, 2),
                correct_given_attempted=round(100 * cga, 2), f1=round(100 * f1, 2), errors=grades.count('ERR'))

if mode == 'gen':
    from hf17load import ld
    import fmt18 as F
    tq = list(ld('mandarjoshi/trivia_qa', 'rc.nocontext', 'train'))[:5]
    shots = ''.join(F.simpleqa(r['question'].rstrip('?') + '?', r['answer']['value']) + '\n\n' for r in tq)
    lm = E.LM(args['--ckpt'], R + '/kf7b65_cfg.json', R + '/tok17/bpe65536_r1.json', 32)
    gens = lm.generate([shots + F.simpleqa(r['problem']) for r in rows], 24, ['\n'])
    with open(O + '/preds.jsonl', 'w') as f:
        for i, (r, g) in enumerate(zip(rows, gens)):
            f.write(json.dumps(dict(idx=i, question=r['problem'], gold=r['answer'], pred=g.strip(), flagged=i in bad)) + '\n')
    print('SQA_GEN_DONE', len(gens), flush=True)
elif mode == 'control':
    T = template(); sub = rows[:100]
    g1 = judge([T.format(question=r['problem'], target=r['answer'], predicted_answer=r['answer']) for r in sub])
    g2 = judge([T.format(question=r['problem'], target=r['answer'], predicted_answer=sub[(i + 37) % 100]['answer']) for i, r in enumerate(sub)])
    g3 = judge([T.format(question=r['problem'], target=r['answer'], predicted_answer="I don't know.") for r in sub])
    out = dict(gold=metrics(g1, None), shuffled=metrics(g2, None), idk=metrics(g3, None))
    json.dump(out, open(O + '/control.json', 'w'), indent=1); print('SQA_CONTROL', json.dumps(out), flush=True)
elif mode == 'grade':
    T = template(); P = [json.loads(l) for l in open(O + '/preds.jsonl')]
    G = judge([T.format(question=p['question'], target=p['gold'], predicted_answer=p['pred']) for p in P])
    with open(O + '/graded.jsonl', 'w') as f:
        for p, g in zip(P, G): f.write(json.dumps(dict(p, grade=g)) + '\n')
    clean = [g for p, g in zip(P, G) if not p['flagged']]
    out = dict(full=metrics(G, None), clean=metrics(clean, None), judge='deepseek-chat', template='openai/simple-evals GRADER_TEMPLATE')
    json.dump(out, open(O + '/result.json', 'w'), indent=1); print('SQA_RESULT', json.dumps(out), flush=True)
