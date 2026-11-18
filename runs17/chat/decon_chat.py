"""Decontamination of chat training data against every set we score, on decoded text.
index: the eval documents of each scored lm-eval task, rendered by lm-eval itself (doc_to_text + target / choices), plus
       the chat-eval prompts (MT-Bench, AlpacaEval, Arena-Hard v0.1 / v2, IFEval, our own chat suites in /opt/chat17/evalsets).
       Tokens: lowercase words [a-z0-9]+ and single CJK characters. Keys: 13-token windows with >= 3 word tokens or
       >= 8 CJK characters (so boilerplate number / punctuation runs do not match), plus whole normalized questions of
       8-12 tokens (shorter questions are too generic to match; longer ones are covered by the windows).
check: a conversation is contaminated if any message shares one 13-token window with the index, or contains a whole
       indexed question. Writes OUT (clean rows) and OUT.removed.jsonl (rows + the matched set).
Positive control (ctl): 300 items per indexed set planted in unrelated filler text must all be caught; and 2,000 clean
       filler conversations must all pass.
usage: decon_chat.py index | ctl | check IN.jsonl OUT.jsonl"""
import collections, glob, hashlib, json, os, pickle, random, re, sys
os.environ.setdefault('HF_HOME', '/opt/chat17/hf'); os.environ.setdefault('HF_DATASETS_OFFLINE', '1'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_TRUST_REMOTE_CODE', '1')
IDX = '/opt/chat17/data/decon_index.pkl'; N = 13
TASKS = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq', 'mmlu', 'leaderboard_mmlu_pro',
         'gsm8k', 'bbh_cot_fewshot', 'minerva_math', 'ceval-valid', 'cmmlu']
TOK = re.compile(r'[a-z0-9]+|[一-鿿㐀-䶿]')
CJK = re.compile(r'[一-鿿㐀-䶿]')


def toks(s): return TOK.findall(s.lower())


def h(t): return int.from_bytes(hashlib.blake2b(' '.join(t).encode(), digest_size=8).digest(), 'little')


def windows(t):
    for i in range(len(t) - N + 1):
        w = t[i:i + N]; c = sum(1 for x in w if CJK.match(x))
        if c >= 8 or (N - c) >= 3 and any(x.isalpha() for x in w if not CJK.match(x)):
            yield h(w)


def task_texts():
    from lm_eval.tasks import TaskManager, get_task_dict
    tm = TaskManager(include_path='/opt/keyframe-v12-20261106/evals17/tasks')
    def leaves(d):
        for k, v in d.items():
            if isinstance(v, dict): yield from leaves(v)
            else: yield (k if isinstance(k, str) else getattr(k, 'group_name', str(k))), v
    for name in TASKS:
        try:
            for sub, task in leaves(get_task_dict([name], tm)):
                for doc in task.eval_docs:
                    q = str(task.doc_to_text(doc))
                    try:
                        tg = task.doc_to_target(doc); ch = task.doc_to_choice(doc) if task.config.doc_to_choice else None
                    except Exception:
                        tg, ch = '', None
                    extra = ' '.join(map(str, ch)) if isinstance(ch, (list, tuple)) else (str(tg) if not isinstance(tg, int) else '')
                    yield name, q, extra
        except Exception as e:
            print('TASK_MISSING', name, repr(e)[:200], flush=True)


def code_texts():
    import datasets
    for path, cfg, split, f in (('openai/openai_humaneval', None, 'test', 'prompt'), ('evalplus/humanevalplus', None, 'test', 'prompt'),
                                ('google-research-datasets/mbpp', 'full', 'test', 'text'), ('google-research-datasets/mbpp', 'sanitized', 'test', 'prompt'),
                                ('evalplus/mbppplus', None, 'test', 'prompt'), ('google/IFEval', None, 'train', 'prompt')):
        try:
            for r in datasets.load_dataset(path, cfg, split=split):
                extra = r.get('canonical_solution') or r.get('code') or ''
                yield path.split('/')[-1] + (('_' + cfg) if cfg else ''), r[f], extra
        except Exception as e:
            print('CODE_SET_MISSING', path, cfg, repr(e)[:160], flush=True)


def chat_texts():
    R = '/opt/chat17/data/raw'
    for f in glob.glob(f'{R}/mt_bench_prompts/raw/question.jsonl'):
        for l in open(f):
            for t in json.loads(l)['prompt']: yield 'mt_bench', t, ''
    for f in glob.glob(f'{R}/alpaca_eval/alpaca_eval.json'):
        for r in json.load(open(f)): yield 'alpaca_eval', r['instruction'], ''
    for f in glob.glob(f'{R}/arena-hard-auto/data/*/question.jsonl'):
        for l in open(f):
            r = json.loads(l); t = r.get('prompt') or (r.get('turns') or [{}])[0].get('content', '')
            yield 'arena_hard', t, ''
    for f in glob.glob(f'{R}/IFEval/*.jsonl'):
        for l in open(f): yield 'ifeval_raw', json.loads(l)['prompt'], ''
    for f in glob.glob('/opt/chat17/evalsets/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            for m in r.get('messages', []):
                if m['role'] == 'user': yield 'own_' + os.path.basename(f)[:-6], m['content'], ''


def build():
    grams, whole, cnt = {}, {}, collections.Counter(); items = {}
    for src in (task_texts(), code_texts(), chat_texts()):
        for name, q, extra in src:
            t = toks(q + ' ' + extra); tq = toks(q)
            items.setdefault(name, []).append(q + ('\n' + extra if extra else ''))
            for g in windows(t): grams.setdefault(g, name)
            for u in (tq, t):                                         # short question / question + options: matched whole
                if 8 <= len(u) < N: whole.setdefault(h(u), name)
            cnt[name] += 1
    pickle.dump(dict(grams=grams, whole=whole, items=items, counts=dict(cnt)), open(IDX, 'wb'))
    print('INDEX', len(grams), 'windows', len(whole), 'questions', json.dumps(dict(sorted(cnt.items()))), flush=True)


G = None
def _load():
    global G
    if G is None: G = pickle.load(open(IDX, 'rb'))
    return G


def hit(text):
    g = _load(); t = toks(text)
    for w in windows(t):
        if w in g['grams']: return g['grams'][w]
    for L in range(8, N):                                        # short questions as contiguous sub-sequences
        for i in range(len(t) - L + 1):
            n = g['whole'].get(h(t[i:i + L]))
            if n: return n
    return None


def hit_row(line):
    r = json.loads(line)
    for m in r.get('messages', []):
        n = hit(m['content'])
        if n: return r, n
    return r, None


def check(inp, out):
    from multiprocessing import Pool
    _load()
    kept = removed = 0; why = collections.Counter()
    with Pool(int(os.environ.get("CHAT17_WORKERS", "48"))) as p, open(out, 'w') as fo, open(out + '.removed.jsonl', 'w') as fr:
        for r, n in p.imap(hit_row, open(inp), chunksize=64):
            if n: removed += 1; why[n] += 1; fr.write(json.dumps(dict(r, decon_hit=n), ensure_ascii=False) + '\n')
            else: kept += 1; fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('DECON', os.path.basename(inp), 'kept', kept, 'removed', removed, json.dumps(dict(why.most_common(12))), flush=True)


def ctl():
    g = _load(); rng = random.Random(7)
    filler = ('The weather turned cold last week, so we spent the afternoon reorganising the garden shed and talking about '
              'plans for the spring. ') * 3
    miss = collections.Counter(); tot = collections.Counter()
    for name, its in g['items'].items():
        for q in rng.sample(its, min(300, len(its))):
            tq = toks(q)
            if len(tq) < 8: continue                                  # not indexed (too short to be specific)
            tot[name] += 1
            if not hit(filler + q + ' ' + filler): miss[name] += 1
    clean_fp = sum(1 for i in range(2000) if hit(f'Conversation {i}: ' + filler + ' 我们周末去爬山，顺便聊聊工作的事情。' * 2))
    ok = not miss and clean_fp == 0
    print('DECON_CONTROL', 'OK' if ok else 'FAIL', 'planted', sum(tot.values()), 'missed', dict(miss), 'false_positives', clean_fp, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'index': build()
    elif cmd == 'ctl': ctl()
    else: check(sys.argv[2], sys.argv[3])
