#!/usr/bin/env python3
"""v15 mid-training reels from the high-quality additions in /opt/data14/raw15 (commonsense, science, math, code).

Formats (aligned with what eval_kf12.py scores):
  cs15_mc    commonsense multiple choice in the MMLU letter template, header "...about common sense.", each item written
             twice with two independent option orders (so no letter is favoured); context, if any, before the question
  cs15_cf    the same items as cloze ("Question: ..\\nAnswer: <text>"), aNLI also as a plain three-sentence story,
             StrategyQA as yes/no with its supporting facts
  sci15_sol  MegaScience and NaturalReasoning: question -> worked answer (NaturalReasoning only when the response contains
             its short reference answer, else question -> reference answer goes to sci15_qa)
  sci15_qa   short verified question/answer pairs (WebInstruct-verified, NaturalReasoning references), 2-5 per document
  math15_gsm OpenMathInstruct-2 GSM8K-style problems in the GSM8K template ("Question: ..\\nAnswer: ..\\n#### N"), 1-4 per doc
  math15_sol short solutions with a final \\boxed answer: OpenMathInstruct-2 MATH-style, OpenR1 reference solutions
  math15_r1  verified R1 reasoning (OpenR1 math-verify-correct, DeepMath, OpenMathReasoning); kept whole when it fits,
             else only the solution after </think>
  code15_mbpp KodCode in the MBPP eval template (question, first tests, ```python solution```), benchmark-similar rows dropped
  code15_inst self-oss-instruct-sc2 (execution-filtered): instruction -> response
  cs15_facts GenericsKB, ConceptNet (relation templates) and ATOMIC 2020 (event templates with names) as short fact paragraphs
  cs15_story ROCStories, SWAG/CODAH situations with their right ending, CommonGen concept sentences
  cs15_howto WikiHow articles (title, step headlines, text); any article sharing a 13-gram with the eval set is dropped whole
  code15_comp CodeContests (Python 3), TACO (train) and OpenCodeReasoning: problem -> solution (+ explanation when short)
Quality gates: math solutions must end in the expected answer (OpenR1 math-verify flags, OpenMathInstruct-2 boxed ==
expected, OpenMathReasoning answer-extracted only); MegaScience and NaturalReasoning worked answers must contain their
short reference answer; KodCode uses the test-passing solution, benchmark-similar rows dropped; items whose normalized
question (the 500 characters before the answer) was already written are dropped. Every item body is checked against the 13-gram eval index; documents are de-duplicated by hash; items are shuffled per
source, grouped into documents, and documents shuffled before writing. Each pod converts the sources it holds.
usage: build_hq15.py --raw /opt/data14/raw15 --out /opt/data14/reels15 --table T --tokenizer J --tag A [--workers 48]
"""
import argparse, glob, json, os, random, re
from multiprocessing import Pool
import pyarrow.parquet as pq
import build_reels_v12 as B

L = 'ABCDEFGH'
MAXC = 12000                              # characters per item (about 3.5-4K tokens)
CS_HEAD = 'The following are multiple choice questions (with answers) about common sense.\n\n'


def rows(raw, repo, pattern='**/*.parquet', exclude=('test',)):
    for f in sorted(glob.glob(f'{raw}/{repo}/{pattern}', recursive=True)):
        if any(f'/{x}' in f or f'{x}-' in os.path.basename(f) for x in exclude):
            continue
        for batch in pq.ParquetFile(f).iter_batches(batch_size=4096):
            yield from batch.to_pylist()


def mc(rng, q, opts, gold, ctx=''):
    """Two letter-format bodies with independent option orders, plus one cloze body."""
    out = []
    for _ in range(2):
        order = list(range(len(opts))); rng.shuffle(order)
        lines = '\n'.join(f'{L[i]}. {opts[j].strip()}' for i, j in enumerate(order))
        out.append(('cs15_mc', CS_HEAD, (ctx.strip() + '\n' if ctx else '') + f'{q.strip()}\n{lines}\nAnswer: {L[order.index(gold)]}'))
    out.append(('cs15_cf', '', (ctx.strip() + '\n' if ctx else '') + f'Question: {q.strip()}\nAnswer: {opts[gold].strip()}'))
    return out


def split_think(t):
    if '</think>' in t:
        think, final = t.split('</think>', 1)
        return think.replace('<think>', '').strip(), final.strip()
    return '', t.strip()


def reasoning(problem, trace, answer):
    think, final = split_think(trace)
    whole = f'Problem: {problem.strip()}\n\nReasoning:\n{think}\n\nSolution:\n{final}' if think else f'Problem: {problem.strip()}\n\nSolution:\n{final}'
    if len(whole) <= MAXC:
        return whole
    if 200 <= len(final) and len(problem) + len(final) <= MAXC:
        return f'Problem: {problem.strip()}\n\nSolution:\n{final}'
    return None


def detok(t):
    """Undo Penn-style tokenization in CosmosQA text ("did n't", "dew .", "( We")."""
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r' ([.,!?;:%)])', r'\1', t)
    return re.sub(r'\( ', '(', t).replace(' - ', '-').strip()


def eqfix(t):
    """WebInstruct keeps Study.com {eq}...{/eq} math markup; turn it into inline LaTeX."""
    t = re.sub(r'\{eq\}\s*', '$', t)
    t = re.sub(r'\s*\{/eq\}', '$', t)
    return re.sub(r'\n{3,}', '\n\n', t).strip()


def norm(s):
    return re.sub(r'[\s$\\{}()]', '', str(s).lower())


# ---------------------------------------------------------------- sources: yield (domain, header, body)
def src_csqa(raw, rng):
    for r in rows(raw, 'tau__commonsense_qa'):
        if r['answerKey'] in r['choices']['label']:
            yield from mc(rng, r['question'], r['choices']['text'], r['choices']['label'].index(r['answerKey']))


def src_siqa(raw, rng):
    for r in rows(raw, 'allenai__social_i_qa'):
        if str(r['label']) in '123' and r['label']:
            yield from mc(rng, r['question'], [r['answerA'], r['answerB'], r['answerC']], int(r['label']) - 1, r['context'])


def src_cosmos(raw, rng):
    for r in rows(raw, 'allenai__cosmos_qa'):
        if 0 <= r['label'] <= 3:
            yield from mc(rng, detok(r['question']), [detok(r[f'answer{i}']) for i in range(4)], r['label'], detok(r['context']))


def src_qasc(raw, rng):
    for r in rows(raw, 'allenai__qasc'):
        if r['answerKey'] in r['choices']['label']:
            gold = r['choices']['label'].index(r['answerKey'])
            for d in mc(rng, r['question'], r['choices']['text'], gold):
                yield d
            yield ('cs15_cf', '', f"{r['fact1'].strip()} {r['fact2'].strip()}\nQuestion: {r['question'].strip()}\nAnswer: {r['choices']['text'][gold]}")


def src_quartz(raw, rng):
    for r in rows(raw, 'allenai__quartz'):
        if r['answerKey'] in r['choices']['label']:
            yield from mc(rng, r['question'], r['choices']['text'], r['choices']['label'].index(r['answerKey']), r['para'])


def src_anli(raw, rng):
    for r in rows(raw, 'allenai__art', exclude=('test',)):
        if r['label'] not in (1, 2):
            continue
        h = [r['hypothesis_1'], r['hypothesis_2']]; g = r['label'] - 1
        q = f"Observation 1: {r['observation_1']}\nObservation 2: {r['observation_2']}\nWhich explanation is more plausible?"
        yield from mc(rng, q, h, g)
        yield ('cs15_cf', '', f"{r['observation_1'].strip()} {h[g].strip()} {r['observation_2'].strip()}")


def src_strategyqa(raw, rng):
    for r in rows(raw, 'ChilleD__StrategyQA'):
        yield ('cs15_cf', '', f"Question: {r['question'].strip()}\nAnswer: {'yes' if r['answer'] else 'no'}\nExplanation: {r['facts'].strip()}")


def src_megascience(raw, rng):
    for r in rows(raw, 'MegaScience__MegaScience'):
        ref = (r.get('reference_answer') or '').strip()
        if ref and len(ref) <= 80 and norm(ref) not in norm(r['answer'] or ''):
            continue                                        # worked answer disagrees with its reference
        if r['answer'] and len(r['question']) + len(r['answer']) <= MAXC:
            yield ('sci15_sol', '', f"Question: {r['question'].strip()}\nAnswer: {r['answer'].strip()}")


def src_natreason(raw, rng):
    for f in glob.glob(f'{raw}/facebook__natural_reasoning/*.jsonl'):
        for line in open(f):
            r = json.loads(line); ref = (r.get('reference_answer') or '').strip(); q = r['question'].strip()
            resp = [x['response'] for x in (r.get('responses') or []) if x.get('response')]
            if ref and len(ref) <= 60 and resp and norm(ref) and norm(ref) in norm(resp[0][-1500:]) and len(q) + len(resp[0]) <= MAXC:
                yield ('sci15_sol', '', f"Question: {q}\nAnswer: {resp[0].strip()}")
            elif ref and len(ref) <= 400:
                yield ('sci15_qa', '', f"Question: {q}\nAnswer: {ref}")


def src_webinstruct(raw, rng):
    for r in rows(raw, 'TIGER-Lab__WebInstruct-verified'):
        if r['answer'] and r.get('answer_type') not in ('String', None, ''):   # checkable answers only (numbers, expressions, choices)
            yield ('sci15_qa', '', f"Question: {eqfix(r['question'])}\nAnswer: {eqfix(r['answer'])}")


def src_omi2(raw, rng):
    for r in rows(raw, 'nvidia__OpenMathInstruct-2'):
        sol, ans = r['generated_solution'].strip(), str(r['expected_answer']).strip()
        if not sol or len(sol) > MAXC:
            continue
        boxed = re.findall(r'\\boxed\{(.*)\}', sol)
        if not boxed or norm(boxed[-1]) != norm(ans):      # solution must end in the expected answer
            continue
        if 'gsm8k' in r['problem_source']:
            sol = re.sub(r'\\boxed\{([^{}]*)\}', r'\1', sol)
            yield ('math15_gsm', '', f"Question: {r['problem'].strip()}\nAnswer: {sol}\n#### {ans}")
        else:
            yield ('math15_sol', '', f"Problem: {r['problem'].strip()}\n\nSolution:\n{sol}")


def src_openr1(raw, rng):
    for r in rows(raw, 'open-r1__OpenR1-Math-220k'):
        if r['solution'] and len(r['problem']) + len(r['solution']) <= MAXC:
            yield ('math15_sol', '', f"Problem: {r['problem'].strip()}\n\nSolution:\n{r['solution'].strip()}\n\nFinal answer: {r['answer']}")
        good = [g for g, ok in zip(r['generations'] or [], r['correctness_math_verify'] or []) if ok]
        if good:
            t = reasoning(r['problem'], min(good, key=len), r['answer'])
            if t:
                yield ('math15_r1', '', t)


def src_deepmath(raw, rng):
    for r in rows(raw, 'zwhe99__DeepMath-103K'):
        sols = [r[f'r1_solution_{i}'] for i in (1, 2, 3) if r.get(f'r1_solution_{i}')]
        if sols:
            t = reasoning(r['question'], min(sols, key=len), r['final_answer'])
            if t:
                yield ('math15_r1', '', t)


def src_omr(raw, rng):
    seen = set()
    for r in rows(raw, 'nvidia__OpenMathReasoning'):
        if r['problem_type'] != 'has_answer_extracted' or r['problem'] in seen:
            continue
        t = reasoning(r['problem'], r['generated_solution'], r['expected_answer'])
        if t:
            seen.add(r['problem']); yield ('math15_r1', '', t)


def src_kodcode(raw, rng):
    for r in rows(raw, 'KodCode__KodCode-V1'):
        if (r.get('benchmark_similarity') or 0) > 0.85 or not r['solution'] or not r['test']:
            continue
        tests = [l for l in r['test'].splitlines() if l.strip().startswith('assert')][:3]
        body = f"Question: {r['question'].strip()}\n" + (f"Tests:\n" + '\n'.join(t.strip() for t in tests) + '\n' if tests else '') + f"Answer:\n```python\n{r['solution'].strip()}\n```"
        if len(body) <= MAXC:
            yield ('code15_mbpp', '', body)


def src_sc2(raw, rng):
    for r in rows(raw, 'bigcode__self-oss-instruct-sc2-exec-filter-50k'):
        yield ('code15_inst', '', f"Question: {r['instruction'].strip()}\nAnswer:\n{r['response'].strip()}")


def src_contests(raw, rng):
    for r in rows(raw, 'deepmind__code_contests', 'data/train-*.parquet', exclude=()):
        py = [s for lang, s in zip(r['solutions']['language'], r['solutions']['solution']) if lang == 3]
        if py and len(r['description']) + len(min(py, key=len)) <= MAXC:
            yield ('code15_comp', '', f"Problem:\n{r['description'].strip()}\n\nSolution:\n```python\n{min(py, key=len).strip()}\n```")


def src_taco(raw, rng):
    for r in rows(raw, 'BAAI__TACO', 'ALL/train-*.parquet', exclude=()):
        try:
            sols = json.loads(r['solutions'] or '[]')
        except ValueError:
            continue
        sols = [s for s in sols if 'input(' in s or 'def ' in s]
        if sols and len(r['question']) + len(min(sols, key=len)) <= MAXC:
            yield ('code15_comp', '', f"Problem:\n{r['question'].strip()}\n\nSolution:\n```python\n{min(sols, key=len).strip()}\n```")


def src_ocr(raw, rng):
    for r in rows(raw, 'nvidia__OpenCodeReasoning', exclude=()):
        _, final = split_think(r['output'] or '')
        body = f"Problem:\n{r['input'].strip()}\n\nSolution:\n{final}" if '```' in final else f"Problem:\n{r['input'].strip()}\n\nSolution:\n```python\n{(r['solution'] or '').strip()}\n```"
        if len(body) <= MAXC and (r['solution'] or '```' in final):
            yield ('code15_comp', '', body)


# ---------------------------------------------------------------- batch c: more commonsense
NAMES = ['Alex', 'Sam', 'Jordan', 'Taylor', 'Morgan', 'Casey', 'Riley', 'Jamie', 'Avery', 'Quinn', 'Maria', 'David', 'Emma', 'Noah', 'Lena', 'Omar']


def src_swag(raw, rng):
    for r in rows(raw, 'allenai__swag', 'regular/*.parquet'):
        if r['label'] in (0, 1, 2, 3):
            ends = [r[f'ending{i}'] for i in range(4)]
            yield from mc(rng, f"{r['sent1'].strip()} {r['sent2'].strip()} ...", ends, r['label'])
            yield ('cs15_story', '', f"{r['sent1'].strip()} {r['sent2'].strip()} {ends[r['label']].strip()}")


def src_codah(raw, rng):
    for r in rows(raw, 'jaredfern__codah', 'codah/*.parquet', exclude=()):
        c = r['candidate_answers']; g = r['correct_answer_idx']
        if 0 <= g < len(c):
            yield from mc(rng, r['question_propmt'] + ' ...', c, g)
            yield ('cs15_story', '', f"{r['question_propmt'].strip()} {c[g].strip()}")


def src_csqa2(raw, rng):
    for f in glob.glob(f'{raw}/tasksource__commonsense_qa_2.0/teach_your_ai_*.json'):
        for line in open(f):
            r = json.loads(line); v = r.get('validations') or []
            if r.get('answer') in ('yes', 'no') and (not v or sum(x == r['answer'] for x in v) * 2 > len(v)):
                yield ('cs15_cf', '', f"Question: {r['question'].strip()}\nAnswer: {r['answer']}")


def src_ecare(raw, rng):
    import pandas as pd
    for f in glob.glob(f'{raw}/12ml__e-CARE/*.csv'):
        for r in pd.read_csv(f).to_dict('records'):
            if r['label'] not in (0, 1):
                continue
            q = f"{r['premise'].strip()} What is the {'cause' if r['question'] == 'cause' else 'effect'}?"
            yield from mc(rng, q, [r['choice1'], r['choice2']], int(r['label']))
            if isinstance(r.get('conceptual_explanation'), str):
                yield ('cs15_cf', '', f"{r['premise'].strip()}\nQuestion: What is the likely {r['question']}?\nAnswer: {[r['choice1'], r['choice2']][int(r['label'])].strip()}\nReason: {r['conceptual_explanation'].strip()}")


def src_riddle(raw, rng):
    for r in rows(raw, 'INK-USC__riddle_sense', 'default/*/*.parquet'):
        if r['answerKey'] in r['choices']['label']:
            yield from mc(rng, r['question'], r['choices']['text'], r['choices']['label'].index(r['answerKey']))


def src_numer(raw, rng):
    for r in rows(raw, 'INK-USC__numer_sense', 'default/train/*.parquet', exclude=()):
        yield ('cs15_cf', '', r['sentence'].replace('<mask>', r['target']).strip())


def src_wiqa(raw, rng):
    for r in rows(raw, 'allenai__wiqa', 'default/*/*.parquet'):
        lab = r['choices']['label']
        if r['answer_label_as_choice'] in lab:
            steps = ' '.join(x.strip().rstrip('.') + '.' for x in r['question_para_step'] if x.strip())
            yield from mc(rng, f"{steps}\n{r['question_stem'].strip()}", r['choices']['text'], lab.index(r['answer_label_as_choice']))


def src_ropes(raw, rng):
    for r in rows(raw, 'allenai__ropes', 'plain_text/*.parquet'):
        a = (r['answers'] or {}).get('text') or []
        if a and len(r['background']) + len(r['situation']) <= MAXC:
            yield ('cs15_cf', '', f"{r['background'].strip()}\n{r['situation'].strip()}\nQuestion: {r['question'].strip()}\nAnswer: {a[0].strip()}")


def src_mctaco(raw, rng):
    for r in rows(raw, 'CogComp__mc_taco', 'plain_text/validation/*.parquet', exclude=()):
        if r['label'] == 1:
            yield ('cs15_cf', '', f"{r['sentence'].strip()}\nQuestion: {r['question'].strip()}\nAnswer: {r['answer'].strip()}")


def src_rocstories(raw, rng):
    for r in rows(raw, 'mintujupally__ROCStories', 'default/train/*.parquet', exclude=()):
        if r['text'] and len(r['text']) > 60:
            yield ('cs15_story', '', r['text'].strip())


def src_commongen(raw, rng):
    for r in rows(raw, 'allenai__common_gen', 'data/*.parquet'):
        yield ('cs15_story', '', f"Concepts: {', '.join(r['concepts'])}\nSentence: {r['target'].strip()}")


def src_generics(raw, rng):
    by = {}
    for r in rows(raw, 'community-datasets__generics_kb', exclude=()):
        t = (r['generic_sentence'] or '').strip()
        if t and (r.get('score') or 0) >= 0.2:
            by.setdefault(r['term'], []).append(t)
    for term, sents in by.items():
        for i in range(0, len(sents), 12):
            yield ('cs15_facts', '', ' '.join(sents[i:i + 12]))


CN = {'IsA': '{a} is a kind of {b}.', 'UsedFor': '{A} is used for {b}.', 'CapableOf': '{A} can {b}.', 'AtLocation': 'You are likely to find {a} in {b}.',
      'HasA': '{A} has {b}.', 'PartOf': '{A} is part of {b}.', 'Causes': '{A} causes {b}.', 'HasPrerequisite': 'To {a}, you need to {b}.',
      'MotivatedByGoal': 'Someone would {a} because they want to {b}.', 'Desires': '{A} wants {b}.', 'HasProperty': '{A} is {b}.',
      'ReceivesAction': '{A} can be {b}.', 'CausesDesire': '{A} makes you want to {b}.', 'MadeOf': '{A} is made of {b}.',
      'HasSubevent': 'When you {a}, you {b}.', 'HasFirstSubevent': 'The first thing you do when you {a} is {b}.',
      'HasLastSubevent': 'The last thing you do when you {a} is {b}.', 'CreatedBy': '{A} is created by {b}.', 'DefinedAs': '{A} is defined as {b}.',
      'LocatedNear': '{A} is often found near {b}.', 'NotDesires': '{A} does not want {b}.', 'NotCapableOf': '{A} cannot {b}.'}


def src_conceptnet(raw, rng):
    import pandas as pd
    by = {}
    for f in glob.glob(f'{raw}/openworld-domains__conceptnet-full-en-essentials/*.csv'):
        for ch in pd.read_csv(f, usecols=['start_text', 'relation_text', 'end_text'], chunksize=500000):
            for a, rel, b in ch.itertuples(index=False):
                t = CN.get(rel)
                if t and isinstance(a, str) and isinstance(b, str) and a != b and len(a) < 60 and len(b) < 80:
                    sent = t.format(a=a, A=a[:1].upper() + a[1:], b=b)
                    by.setdefault(a, []).append(sent[:1].upper() + sent[1:])
    for a, facts in by.items():
        if len(facts) >= 2:
            for i in range(0, len(facts), 15):
                yield ('cs15_facts', '', ' '.join(facts[i:i + 15]))


AT = {'xIntent': '{X} did this because {X} wanted {t}.', 'xNeed': 'Before that, {X} needed {t}.', 'xAttr': '{X} is seen as {t}.',
      'xEffect': 'As a result, {X} {t}.', 'xReact': 'Afterwards, {X} feels {t}.', 'xWant': 'Then {X} wants {t}.', 'oEffect': 'As a result, {Y} {t}.',
      'oReact': '{Y} feels {t}.', 'oWant': '{Y} then wants {t}.', 'HinderedBy': 'This could be prevented if {t}.', 'xReason': 'This is because {t}.',
      'isAfter': 'This happens after {t}.', 'isBefore': 'This happens before {t}.', 'Causes': 'This causes {t}.', 'HasSubEvent': 'This includes {t}.',
      'ObjectUse': '{E} is used to {t}.', 'AtLocation': '{E} is found at {t}.', 'CapableOf': '{E} can {t}.', 'HasProperty': '{E} is {t}.',
      'MadeUpOf': '{E} is made up of {t}.', 'Desires': '{E} wants {t}.', 'NotDesires': '{E} does not want {t}.'}


def _clean(t):
    return re.sub(r'\s+', ' ', t).strip().rstrip('.').strip()


def _join(xs):
    xs = list(dict.fromkeys(x for x in xs if x))[:3]
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def src_atomic(raw, rng):
    by = {}
    for r in rows(raw, 'Estwld__atomic2020-origin-drop_duplicates', exclude=('test',)):
        t = _clean(r['tail'] or '')
        if t and t.lower() not in ('none', 'x', 'y') and r['relation'] in AT and '___' not in t and not re.search(r'\b[XY]\b', t):
            by.setdefault(r['event'], {}).setdefault(r['relation'], []).append(t)
    for ev, rels in by.items():
        x, y = rng.sample(NAMES, 2)
        sub = lambda z: z.replace("PersonX's", f"{x}'s").replace('PersonX', x).replace("PersonY's", f"{y}'s").replace('PersonY', y).replace('___', 'something')
        social = 'PersonX' in ev
        head = _clean(sub(ev))
        if not head:
            continue
        sents = [head[:1].upper() + head[1:] + '.'] if social else []
        E = head[:1].upper() + head[1:]
        for rel, tails in rels.items():
            tails = [sub(t) for t in tails]
            if rel in ('oEffect', 'oReact', 'oWant'):
                own = [t for t in tails if t.startswith(y)]            # tail already names the other person
                if own:
                    sents.append(own[0][:1].upper() + own[0][1:] + '.'); continue
            if rel in ('xEffect',):
                tails = [t[len(x):].strip() if t.startswith(x) else t for t in tails]
            if not social and rel in ('xIntent', 'xNeed', 'xAttr', 'xEffect', 'xReact', 'xWant', 'oEffect', 'oReact', 'oWant'):
                continue
            sents.append(AT[rel].format(X=x, Y=y if social else 'others', E=E, t=_join(tails)))
        if len(sents) >= 3:
            yield ('cs15_facts', '', ' '.join(sents))


def src_wikihow(raw, rng):
    import pandas as pd
    for f in glob.glob(f'{raw}/Lajvi__wikihowAll/*.csv'):
        for r in pd.read_csv(f).to_dict('records'):
            title, text = r.get('title'), r.get('text')
            if not isinstance(title, str) or not isinstance(text, str) or len(text) < 300:
                continue
            title = re.sub(r'\d+$', '', title.strip())
            body = re.sub(r'\n{2,}', '\n', text).strip()
            steps = [x.strip().rstrip(',') for x in str(r.get('headline') or '').split('\n') if x.strip()]
            doc = f"{title}\n\n" + (('Steps: ' + ' '.join(steps) + '\n\n') if steps else '') + body
            yield ('cs15_howto', '', doc[:MAXC])


SOURCES = dict(csqa=src_csqa, siqa=src_siqa, cosmos=src_cosmos, qasc=src_qasc, quartz=src_quartz, anli=src_anli, strategyqa=src_strategyqa,
               megascience=src_megascience, natreason=src_natreason, webinstruct=src_webinstruct, omi2=src_omi2, openr1=src_openr1,
               deepmath=src_deepmath, omr=src_omr, kodcode=src_kodcode, sc2=src_sc2, contests=src_contests, taco=src_taco, ocr=src_ocr,
               swag=src_swag, codah=src_codah, csqa2=src_csqa2, ecare=src_ecare, riddle=src_riddle, numer=src_numer, wiqa=src_wiqa,
               ropes=src_ropes, mctaco=src_mctaco, rocstories=src_rocstories, commongen=src_commongen, generics=src_generics,
               conceptnet=src_conceptnet, atomic=src_atomic, wikihow=src_wikihow)
NEEDS = dict(csqa='tau__commonsense_qa', siqa='allenai__social_i_qa', cosmos='allenai__cosmos_qa', qasc='allenai__qasc', quartz='allenai__quartz',
             anli='allenai__art', strategyqa='ChilleD__StrategyQA', megascience='MegaScience__MegaScience', natreason='facebook__natural_reasoning',
             webinstruct='TIGER-Lab__WebInstruct-verified', omi2='nvidia__OpenMathInstruct-2', openr1='open-r1__OpenR1-Math-220k',
             deepmath='zwhe99__DeepMath-103K', omr='nvidia__OpenMathReasoning', kodcode='KodCode__KodCode-V1', sc2='bigcode__self-oss-instruct-sc2-exec-filter-50k',
             contests='deepmind__code_contests', taco='BAAI__TACO', ocr='nvidia__OpenCodeReasoning',
             swag='allenai__swag', codah='jaredfern__codah', csqa2='tasksource__commonsense_qa_2.0', ecare='12ml__e-CARE',
             riddle='INK-USC__riddle_sense', numer='INK-USC__numer_sense', wiqa='allenai__wiqa', ropes='allenai__ropes', mctaco='CogComp__mc_taco',
             rocstories='mintujupally__ROCStories', commongen='allenai__common_gen', generics='community-datasets__generics_kb',
             conceptnet='openworld-domains__conceptnet-full-en-essentials', atomic='Estwld__atomic2020-origin-drop_duplicates', wikihow='Lajvi__wikihowAll')
QSEEN = set()
GROUP = dict(cs15_mc=(1, 5), cs15_cf=(1, 5), cs15_story=(2, 6), cs15_facts=(1, 3), sci15_qa=(2, 5), math15_gsm=(1, 4))     # items per document; others 1


def check(bodies):
    return [not B.contaminated(b) for b in bodies]


def init(table, tokenizer):
    B.setup(tokenizer, table, '', '')


def main():
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'table', 'tokenizer', 'tag'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=48); ap.add_argument('--only', default='')
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    report = {}
    with Pool(a.workers, initializer=init, initargs=(a.table, a.tokenizer)) as pool:
        for name, fn in SOURCES.items():
            if (a.only and name not in a.only.split(',')) or not os.path.isdir(f'{a.raw}/{NEEDS[name]}'):
                continue
            rng = random.Random(f'v15-{name}')
            items = list(fn(a.raw, rng))
            ok = []
            for i in range(0, len(items), 20000):
                chunk = items[i:i + 20000]
                parts = [[b for _, _, b in chunk[j:j + 500]] for j in range(0, len(chunk), 500)]
                ok += [x for p in pool.map(check, parts) for x in p]
            kept, n_qdup = [], 0
            for it, k in zip(items, ok):
                if not k:
                    continue
                qk = norm(re.split(r'\nAnswer|\n\nSolution|\n\nReasoning', it[2], maxsplit=1)[0][-500:])   # the question itself, after any shared context
                if it[0] not in ('cs15_mc',) and qk in QSEEN:     # letter items are written twice on purpose
                    n_qdup += 1; continue
                QSEEN.add(qk); kept.append(it)
            st = report[name] = dict(items=len(items), contaminated=sum(1 for k in ok if not k), question_duplicate=n_qdup, docs=0, tokens=0, bytes=0, duplicate=0, by_domain={})
            by = {}
            for dom, head, body in kept:
                by.setdefault((dom, head), []).append(body)
            docs = []
            for (dom, head), bodies in by.items():
                rng.shuffle(bodies); lo, hi = GROUP.get(dom, (1, 1)); i = 0
                while i < len(bodies):
                    k = lo if hi == 1 or rng.random() < .4 else rng.randint(lo, hi)
                    docs.append((dom, head + '\n\n'.join(bodies[i:i + k]))); i += k
            rng.shuffle(docs)
            streams, texts, seen = {}, {}, set()
            for dom, text in docs:
                h = B.doc_hash(text)
                if h in seen:
                    st['duplicate'] += 1; continue
                seen.add(h)
                if dom not in streams:
                    os.makedirs(f'{a.out}/{dom}', exist_ok=True)
                    streams[dom] = open(f'{a.out}/{dom}/{a.tag}_{name}.u16.tmp', 'wb'); texts[dom] = []
                    st['by_domain'][dom] = dict(tokens=0, bytes=0, docs=0)
                texts[dom].append(text)
                if len(texts[dom]) >= 512:
                    B.flush(texts[dom], streams[dom], [], st['by_domain'][dom])
            for dom in streams:
                B.flush(texts[dom], streams[dom], [], st['by_domain'][dom]); streams[dom].close()
                os.replace(f'{a.out}/{dom}/{a.tag}_{name}.u16.tmp', f'{a.out}/{dom}/{a.tag}_{name}.u16')
                st['docs'] += st['by_domain'][dom]['docs']; st['tokens'] += st['by_domain'][dom]['tokens']
            print('SRC', name, json.dumps(st), flush=True)
            if docs:
                print('EXAMPLE', name, repr(docs[0][1][:700]), flush=True)
            json.dump(report, open(f'{a.out}/report_{a.tag}.json', 'w'), indent=1)
    print('BUILD15_DONE', flush=True)


if __name__ == '__main__':
    main()
