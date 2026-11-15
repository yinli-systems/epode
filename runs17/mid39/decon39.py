"""decon39: one decontamination index for the mid39 build over EVERY test / validation split we score (2026-11-15).
items: (set, question, full_text). question = what a training item would restate (the problem / question / prompt);
full_text = question + options / passage / reference answer (catches passage and solution copies).
A training document is contaminated when
  q-level   its question part equals a test question (normalized words, >= 6 tokens) or shares >= max(2, 40%) of the test
            question's rare 5-word sequences (rare = in <= 10 questions of that set), confirmed by the symmetric word-order
            similarity of math36 (>= 70% of the test question and >= 50% of the training question), or
  13-gram   the decoded document shares >= 2 valid 13-token windows (decon36 rule: >= 3 word tokens) with one test item.
Positive control: every set's own items, planted in filler text, through the same code path.
usage: decon39.py items | ctl"""
import os, sys, re, json, random, collections, numpy as np
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
from decon36 import hashes, TOK
W = '/opt/t18/weak/m39'; os.makedirs(W, exist_ok=True)
def norm(s): return ' '.join(re.findall(r'[a-z0-9]+|[一-鿿぀-ヿ]', s.lower()))
def g5(s):
    w = norm(s).split(); return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}
def ld(*a, **k):
    import datasets
    err = ''
    for off in ('1', '0'):
        os.environ['HF_DATASETS_OFFLINE'] = os.environ['HF_HUB_OFFLINE'] = off
        try: return datasets.load_dataset(*a, **k)
        except Exception as e: err = repr(e)[:150]
    print('MISSING', a, k.get('split'), err, flush=True); return []
def S(x): return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) if x is not None else ''
def items():
    out = []; c = collections.Counter()
    def add(s, q, full=''):
        q = S(q).strip()
        if q: out.append((s, q, (q + '\n' + S(full)).strip())); c[s] += 1
    # earlier sets: test30 (MMLU, MMLU-Pro, ARC, GSM8K, GSM-Symbolic, GSM-Plus) and math36 (MATH, AIME, HMMT, HLE, BBEH, AGIEval, MGSM, AQuA, MathQA)
    T = json.load(open('/opt/t18/weak/kf/test30_questions.json'))
    for s, q in zip(T['sets'], T['questions']): add(s, q)
    for s, q, sol in json.load(open('/opt/t18/weak/math36/items.json')): add(s, q, sol)
    # MMLU with options and MMLU-Pro with options (full text), all subjects
    for r in ld('cais/mmlu', 'all', split='test'): add('mmlu_full', r['question'], ' '.join(r['choices']))
    for r in ld('cais/mmlu', 'all', split='validation'): add('mmlu_val', r['question'], ' '.join(r['choices']))
    for r in ld('TIGER-Lab/MMLU-Pro', split='test'): add('mmlu_pro_full', r['question'], ' '.join(r['options']))
    for cfg in ('gpqa_diamond', 'gpqa_extended', 'gpqa_main'):
        for r in ld('Idavidrein/gpqa', cfg, split='train'): add('gpqa', r.get('Question'), ' '.join(S(r.get(k)) for k in ('Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3')))
    for r in ld('m-a-p/SuperGPQA', split='train'): add('supergpqa', r.get('question'), ' '.join(map(S, r.get('options') or [])))
    for r in ld('openlifescienceai/medmcqa', split='validation'): add('medmcqa_val', r['question'], ' '.join(S(r[k]) for k in ('opa', 'opb', 'opc', 'opd')))
    for r in ld('GBaker/MedQA-USMLE-4-options', split='test'): add('medqa_test', r['question'], S(r.get('options')))
    try:
        import datasets
        for cfg in datasets.get_dataset_config_names('haonan-li/cmmlu'):
            for r in ld('haonan-li/cmmlu', cfg, split='test'): add('cmmlu', r['Question'], ' '.join(S(r[k]) for k in 'ABCD'))
    except Exception as e: print('MISSING cmmlu configs', repr(e)[:100], flush=True)
    try:
        import datasets
        for cfg in datasets.get_dataset_config_names('ceval/ceval-exam'):
            for sp in ('val', 'test', 'dev'):
                for r in ld('ceval/ceval-exam', cfg, split=sp): add('ceval', r['question'], ' '.join(S(r[k]) for k in 'ABCD'))
    except Exception as e: print('MISSING ceval configs', repr(e)[:100], flush=True)
    # commonsense / science (validation or test splits, whichever we score)
    for r in ld('Rowan/hellaswag', split='validation'): add('hellaswag', r['ctx'], ' '.join(r['endings']))
    for r in ld('Rowan/hellaswag', split='test'): add('hellaswag', r['ctx'], ' '.join(r['endings']))
    for r in ld('baber/piqa', split='validation'): add('piqa', r['goal'], r['sol1'] + ' ' + r['sol2'])
    for r in ld('allenai/winogrande', 'winogrande_xl', split='validation', trust_remote_code=True): add('winogrande', r['sentence'], r['option1'] + ' ' + r['option2'])
    for r in ld('allenai/openbookqa', 'main', split='test'): add('obqa', r['question_stem'], ' '.join(r['choices']['text']))
    for r in ld('allenai/sciq', split='test'): add('sciq', r['question'], r['support'] + ' ' + r['correct_answer'])
    for r in ld('allenai/social_i_qa', split='validation', trust_remote_code=True): add('siqa', r['context'] + ' ' + r['question'], ' '.join(S(r[k]) for k in ('answerA', 'answerB', 'answerC')))
    for r in ld('tau/commonsense_qa', split='validation'): add('csqa', r['question'], ' '.join(r['choices']['text']))
    for sp in ('validation', 'test'):
        for r in ld('allenai/qasc', split=sp): add('qasc', r['question'], ' '.join(r['choices']['text']))
        for r in ld('aps/super_glue', 'copa', split=sp, trust_remote_code=True): add('copa', r['premise'], r['choice1'] + ' ' + r['choice2'])
    for r in ld('google/boolq', split='validation'): add('boolq', r['question'], r['passage'])
    # reading
    for r in ld('ehovy/race', 'all', split='test'): add('race', r['question'], r['article'] + ' ' + ' '.join(r['options']))
    for r in ld('ucinlp/drop', split='validation'): add('drop', r['question'], r['passage'])
    for r in ld('stanfordnlp/coqa', split='validation'): [add('coqa', q, r['story']) for q in r['questions'][:1]]
    for r in ld('rajpurkar/squad', split='validation'): add('squad', r['question'], r['context'])
    for r in ld('mandarjoshi/trivia_qa', 'rc.nocontext', split='validation'): add('triviaqa', r['question'], S(r['answer'].get('value')))
    for r in ld('google-research-datasets/nq_open', split='validation'): add('nq', r['question'], ' '.join(r['answer']))
    for r in ld('basicv8vc/SimpleQA', split='test'): add('simpleqa', r.get('problem'), r.get('answer'))
    for r in ld('truthfulqa/truthful_qa', 'generation', split='validation'): add('truthfulqa', r['question'], r['best_answer'])
    # code
    for r in ld('openai/openai_humaneval', split='test'): add('humaneval', r['prompt'], r['canonical_solution'])
    for r in ld('evalplus/humanevalplus', split='test'): add('humanevalplus', r['prompt'], r['canonical_solution'])
    for r in ld('evalplus/mbppplus', split='test'): add('mbppplus', r['prompt'], r['code'])
    for sp in ('test', 'validation', 'prompt', 'train'):                 # MBPP: every split we score from, and MBPP+ draws on all four
        for r in ld('google-research-datasets/mbpp', 'full', split=sp): add('mbpp_' + sp, r['text'], r['code'] + '\n' + '\n'.join(r['test_list']))
    for r in ld('cruxeval-org/cruxeval', split='test'): add('crux', r['code'], r['input'] + ' ' + r['output'])
    for r in ld('CohereForAI/lbpp', split='test'): add('lbpp', r.get('instruction'), r.get('completion'))
    for r in ld('livecodebench/code_generation_lite', split='test', version_tag='release_v6', trust_remote_code=True): add('lcb', r.get('question_content'), '')
    # reasoning / other scored sets
    for r in ld('SaylorTwift/bbh', 'all', split='test'): add('bbh', r.get('input'), r.get('target'))
    for cfg in ('logiqa-en', 'lsat-ar', 'logiqa-zh', 'jec-qa-kd', 'gaokao-chinese'):
        for r in ld(f'hails/agieval-{cfg}', split='test'): add('agieval_' + cfg, r.get('query'), '')
    for r in ld('lucasmccabe/logiqa', split='test', trust_remote_code=True): add('logiqa', S(r.get('context')) + ' ' + S(r.get('query')), '')
    for r in ld('metaeval/reclor', split='validation'): add('reclor', S(r.get('context')) + ' ' + S(r.get('question')), '')
    for r in ld('ChilleD/StrategyQA', split='test'): add('strategyqa', r.get('question'), r.get('facts'))
    for r in ld('arc-agi-community/arc-agi-2', split='evaluation'): add('arc_agi2', S(r)[:2000], '')
    for r in ld('SciCode1/SciCode', split='test'): add('scicode', S(r.get('problem_description_main')), '')
    json.dump(out, open(f'{W}/items39.json', 'w'), ensure_ascii=False)
    print('ITEMS39', len(out), json.dumps(dict(sorted(c.items())), ensure_ascii=False), flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'items': items()
