"""Download the test (and validation) splits of every base-model benchmark in reports/benchmarks17.md, and write their
texts (questions, contexts, choices, answers, solutions, code prompts) to /opt/evals17/decon/<name>.txt, one item per
line, for the 13-gram decontamination index. Public datasets only; failures are logged and skipped.
usage: fetch_decon17.py"""
import json, os, re, sys, traceback
from datasets import load_dataset
OUT = '/opt/evals17/decon'
J = []
def add(name, repo, config=None, splits=('test', 'validation'), fields=None):
    J.append((name, repo, config, splits, fields))
for n, r, c in [('arc_c', 'allenai/ai2_arc', 'ARC-Challenge'), ('arc_e', 'allenai/ai2_arc', 'ARC-Easy'), ('hellaswag', 'Rowan/hellaswag', None),
                ('winogrande', 'allenai/winogrande', 'winogrande_xl'), ('piqa', 'ybisk/piqa', None), ('boolq', 'google/boolq', None),
                ('obqa', 'allenai/openbookqa', 'main'), ('sciq', 'allenai/sciq', None), ('csqa', 'tau/commonsense_qa', None),
                ('siqa', 'allenai/social_i_qa', None), ('mmlu', 'cais/mmlu', 'all'), ('mmlu_redux', 'edinburgh-dawg/mmlu-redux-2.0', None),
                ('mmlu_pro', 'TIGER-Lab/MMLU-Pro', None), ('supergpqa', 'm-a-p/SuperGPQA', None), ('ceval', 'ceval/ceval-exam', None),
                ('cmmlu', 'haonan-li/cmmlu', None), ('agieval', 'baber/agieval', None), ('drop', 'ucinlp/drop', None),
                ('squad', 'rajpurkar/squad', None), ('nq', 'google-research-datasets/nq_open', None), ('coqa', 'stanfordnlp/coqa', None),
                ('triviaqa', 'mandarjoshi/trivia_qa', 'rc.nocontext'), ('lambada', 'EleutherAI/lambada_openai', 'default'),
                ('medmcqa', 'openlifescienceai/medmcqa', None), ('medqa', 'GBaker/MedQA-USMLE-4-options', None),
                ('gsm8k', 'openai/gsm8k', 'main'), ('gsm_symbolic', 'apple/GSM-Symbolic', 'main'), ('math', 'EleutherAI/hendrycks_math', None),
                ('mgsm', 'juletxara/mgsm', None), ('humaneval', 'openai/openai_humaneval', None), ('humanevalplus', 'evalplus/humanevalplus', None),
                ('mbpp', 'google-research-datasets/mbpp', 'full'), ('mbppplus', 'evalplus/mbppplus', None), ('cruxeval', 'cruxeval-org/cruxeval', None),
                ('bigcodebench', 'bigcode/bigcodebench', None), ('ds1000', 'xlangai/DS-1000', None), ('lbpp', 'CohereForAI/lbpp', None),
                ('mmmlu', 'openai/MMMLU', None), ('include', 'CohereForAI/include-base-44', None), ('truthfulqa', 'truthfulqa/truthful_qa', 'generation'),
                ('ifeval', 'google/IFEval', None), ('livecodebench', 'livecodebench/code_generation_lite', None)]:
    add(n, r, c)
TXT_KEYS = ('question', 'query', 'prompt', 'problem', 'solution', 'answer', 'choices', 'options', 'context', 'passage', 'ctx', 'endings',
            'sentence', 'option1', 'option2', 'goal', 'sol1', 'sol2', 'question_stem', 'support', 'canonical_solution', 'text', 'input',
            'target', 'story', 'questions', 'answers', 'code', 'test', 'instruction', 'opa', 'opb', 'opc', 'opd', 'exp', 'A', 'B', 'C', 'D',
            'question_content', 'starter_code', 'complete_prompt', 'best_answer', 'correct_answers')
def texts(v):
    if isinstance(v, str): yield v
    elif isinstance(v, (list, tuple)):
        for x in v: yield from texts(x)
    elif isinstance(v, dict):
        for x in v.values(): yield from texts(x)
if __name__ == "__main__":
  pass
for name, repo, config, splits, fields in (J if __name__ == "__main__" else []):
    n = 0
    try:
        with open(f'{OUT}/{name}.txt', 'w') as f:
            for sp in splits:
                try: ds = load_dataset(repo, config, split=sp) if config else load_dataset(repo, split=sp)
                except Exception: continue
                for row in ds:
                    parts = [t for k in TXT_KEYS if k in row for t in texts(row[k]) if isinstance(t, str) and len(t.strip()) >= 8]
                    if parts:
                        f.write(re.sub(r'\s+', ' ', ' \n '.join(parts)).strip()[:20000] + '\n'); n += 1
        print('DECON', name, n, flush=True)
    except Exception as e:
        print('DECON_FAIL', name, type(e).__name__, str(e)[:150], flush=True)
print('DECON_FETCH_DONE', flush=True)

