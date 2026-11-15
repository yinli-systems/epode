"""tpl39: benchmark-exact templates rendered by lm-eval 0.4.13's OWN task objects (2026-11-15).
For a task T and a doc d (the task's own schema, after its process_docs) the exact item is
    description + T.doc_to_text(d) + T.config.target_delimiter + <gold continuation>
with the gold continuation = T.doc_to_choice(d)[T.doc_to_target(d)] for multiple_choice tasks, T.doc_to_target(d) for
generation tasks; k items are joined by T.config.fewshot_delimiter (k-shot shape, k = 0..4 preceding items).
  check      for every task, a TEST doc rendered by this function must equal what lm-eval builds itself
             (T.fewshot_context(doc, 0) + target_delimiter + gold) -> 'TPLCHECK ok/FAIL'
  train      commonsense / science tasks from T.training_docs(): hellaswag, winogrande, arc_easy, arc_challenge,
             openbookqa, piqa, boolq, sciq, commonsense_qa, social_iqa, copa.  Labels of the noisy sets (boolq, arc,
             openbookqa, sciq, commonsense_qa, social_iqa) must agree with a blind DeepSeek answer (cached by question);
             boolq exactly 50/50.  ~25% of items in an ALTERNATIVE layout (lettered "(A) ...", "Answer: <letter>",
             numbered options), so the skill is learnt, not one string.  One set per task: tpl_<task>_m39.
usage: tpl39.py check | train"""
import os, sys, re, json, random, hashlib, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', HF_ALLOW_CODE_EVAL='1', TOKENIZERS_PARALLELISM='false')
sys.path[:0] = ['/opt/keyframe-v12-20261106', '/opt/t18/weak']
from lm_eval.tasks import TaskManager, get_task_dict
TM = TaskManager(include_path='/opt/keyframe-v12-20261106/evals17/tasks')
def task(name):
    td = get_task_dict([name], TM)
    t = td[name] if name in td else list(td.values())[0]
    while isinstance(t, dict): t = list(t.values())[0]
    return t
def gold(T, d):
    tg = T.doc_to_target(d)
    if T.OUTPUT_TYPE == 'multiple_choice':
        ch = T.doc_to_choice(d)
        if isinstance(tg, str) and not tg.isdigit(): return tg
        return ch[int(tg)]
    if isinstance(tg, list): return str(tg[0])               # triviaqa / nq_open: the first gold alias
    return str(tg)
def render(T, d):
    """exact lm-eval item: context + target_delimiter + gold continuation (winogrande: multiple-input task)"""
    txt = T.doc_to_text(d)
    if isinstance(txt, int):                                  # winogrande: the context varies with the option
        ctx = T.doc_to_choice(d)[txt]; return ctx + T.config.target_delimiter + str(T.doc_to_target(d))
    return txt + T.config.target_delimiter + gold(T, d)
def check():
    res = {}
    for name in ('hellaswag', 'winogrande', 'arc_easy', 'arc_challenge', 'openbookqa', 'piqa', 'boolq', 'sciq', 'commonsense_qa', 'social_iqa', 'copa',
                 'gsm8k', 'gsm8k_cot', 'minerva_math_algebra', 'humaneval', 'mbpp', 'triviaqa', 'nq_open', 'drop', 'race', 'mmlu_anatomy', 'leaderboard_mmlu_pro', 'cmmlu_agronomy', 'ceval-valid_accountant'):
        try:
            T = task(name); docs = list(T.test_docs() if T.has_test_docs() else T.validation_docs()); d = docs[0]
            ours = render(T, d)
            ctx = T.fewshot_context(d, 0)
            txt = T.doc_to_text(d)
            if isinstance(txt, int): ref = T.doc_to_choice(d)[txt] + T.config.target_delimiter + str(T.doc_to_target(d))
            else: ref = ctx + T.config.target_delimiter + gold(T, d)
            desc = T.config.description or ''
            ok = ref == (desc + ours if desc and not ours.startswith(desc) else ours)
            res[name] = {'ok': ok, 'output_type': T.OUTPUT_TYPE, 'target_delimiter': T.config.target_delimiter, 'fewshot_delimiter': T.config.fewshot_delimiter,
                         'description': (desc[:80] if desc else ''), 'ours_head': ours[:160], 'ref_head': ref[:160] if not ok else ''}
            print('TPLCHECK', 'ok  ' if ok else 'FAIL', name, json.dumps(res[name]['ours_head'])[:150], flush=True)
        except Exception as e:
            res[name] = {'ok': False, 'error': repr(e)[:200]}; print('TPLCHECK ERR ', name, repr(e)[:200], flush=True)
    json.dump(res, open('/opt/t18/weak/m39/tplcheck.json', 'w'), indent=1, ensure_ascii=False)
    print('TPLCHECK_SUMMARY', sum(v['ok'] for v in res.values()), 'of', len(res), flush=True)
CACHE = '/opt/t18/weak/m39/blind_cache.jsonl'
def blind_filter(T, docs, name):
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    cache = {}
    if os.path.exists(CACHE):
        for l in open(CACHE): x = json.loads(l); cache[x['k']] = x['ok']
    def key(d): return hashlib.md5((name + T.doc_to_text(d) if not isinstance(T.doc_to_text(d), int) else name + json.dumps(d, sort_keys=True, default=str)).encode()).hexdigest()
    def one(d):
        k = key(d)
        if k in cache: return k, cache[k]
        try:
            ch = T.doc_to_choice(d); g = gold(T, d); rr = random.Random(k); o = list(ch); rr.shuffle(o); L = 'ABCDEFGHIJ'
            stem = T.doc_to_text(d)
            if name == 'boolq':
                out = chat([{'role': 'user', 'content': stem.replace('\nAnswer:', '') + '\nAnswer yes or no only.'}], f'tpl_{name}', max_tokens=3)
                v = (out or '').strip().lower(); okk = (v.startswith('yes') and g.strip() == 'yes') or (v.startswith('no') and g.strip() == 'no')
            else:
                out = chat([{'role': 'user', 'content': stem.replace('\nAnswer:', '').replace('Answer:', '') + '\n' + '\n'.join(f'{L[i]}. {x}' for i, x in enumerate(o)) + '\nAnswer with the letter of the best option only.'}], f'tpl_{name}', max_tokens=3)
                m = re.search(r'[A-J]', out or ''); okk = bool(m) and o[L.index(m.group(0))] == g
        except Exception: okk = False
        return k, okk
    with ThreadPoolExecutor(24) as ex: R = list(ex.map(one, docs))
    with open(CACHE, 'a') as f:
        for k, v in R:
            if k not in cache: f.write(json.dumps({'k': k, 'ok': v}) + '\n'); cache[k] = v
    keep = [d for d, (_, v) in zip(docs, R) if v]
    print('TPL blind', name, 'agree', len(keep), 'of', len(docs), 'spent $%.3f' % spent(), flush=True)
    return keep
def alt(T, d, rng):
    """alternative layouts for multiple-choice items: lettered options (A. / (A) / 1.) with a letter answer"""
    ch = T.doc_to_choice(d); g = gold(T, d); stem = T.doc_to_text(d).rstrip()
    stem = re.sub(r'\s*(Answer|A):\s*$', '', stem)
    o = list(ch); rng.shuffle(o); k = o.index(g); st = rng.choice(['A.', '(A)', '1.'])
    lab = (lambda i: f"{'ABCDEFGHIJ'[i]}.") if st == 'A.' else (lambda i: f"({'ABCDEFGHIJ'[i]})") if st == '(A)' else (lambda i: f"{i + 1}.")
    ans = 'ABCDEFGHIJ'[k] if st != '1.' else str(k + 1)
    return stem + '\n' + '\n'.join(f'{lab(i)} {x}' for i, x in enumerate(o)) + f'\nAnswer: {ans}', ans
ALL = ('hellaswag', 'winogrande', 'arc_easy', 'arc_challenge', 'openbookqa', 'piqa', 'boolq', 'sciq', 'commonsense_qa', 'social_iqa', 'copa')
def train(names=ALL, suf=''):
    """suf='b' rebuild (2026-11-15): commonsense_qa's lm-eval layout already lists lettered options and its choices are the
    bare letters, so alt() stacked a second list of letters; tasks whose choices are bare letters get no alternative layout"""
    from m39lib import finalize
    rng = random.Random(3939)
    for name in names:
        T = task(name)
        if not T.has_training_docs(): print('TPL no training docs', name, flush=True); continue
        docs = list(T.training_docs()); n0 = len(docs)
        if name in ('boolq', 'arc_easy', 'arc_challenge', 'openbookqa', 'sciq', 'commonsense_qa', 'social_iqa'): docs = blind_filter(T, docs, name)
        if name == 'boolq':
            y = [d for d in docs if gold(T, d).strip() == 'yes']; n = [d for d in docs if gold(T, d).strip() == 'no']
            rng.shuffle(y); docs = y[:len(n)] + n
        rng.shuffle(docs); items = []; lh = collections.Counter()
        for d in docs:
            txt = T.doc_to_text(d)
            q = (d.get('question') or d.get('ctx') or d.get('goal') or d.get('sentence') or d.get('premise') or d.get('question_stem') or (txt if isinstance(txt, str) else '')) if isinstance(d, dict) else ''
            if T.OUTPUT_TYPE == 'multiple_choice' and not isinstance(txt, int) and name not in ('copa', 'boolq') and not all(len(str(c).strip()) == 1 for c in T.doc_to_choice(d)) and rng.random() < 0.25:
                t, a = alt(T, d, rng); lh['alt_' + a] += 1; items.append((t, q, 'alt'))
            else:
                items.append((render(T, d), q, 'exact'))
        desc = T.config.description or ''; fd = T.config.fewshot_delimiter; out = []; i = 0
        while i < len(items):
            k = rng.choice([1, 1, 2, 3, 4, 5]); g = items[i:i + k]; i += k
            out.append({'text': desc + fd.join(t for t, _, _ in g), 'qs': [q for _, q, _ in g if q]})
        print('TPL', name, 'train', n0, 'kept', len(docs), 'docs', len(out), 'alt_letters', dict(sorted(lh.items())), flush=True)
        finalize(f'tpl_{name}_m39{suf}', out)
if __name__ == '__main__':
    if sys.argv[1] == 'train' and len(sys.argv) > 2: train(tuple(sys.argv[2].split(',')), sys.argv[3])
    else: {'check': check, 'train': train}[sys.argv[1]]()
    print('TPL39_DONE', sys.argv[1], flush=True)
