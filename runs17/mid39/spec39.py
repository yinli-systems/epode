"""spec39: knowledge sets from open sources, plain text, verified (2026-11-15).
spec_<cfg>_m39  nvidia/Nemotron-Pretraining-Specialized-v1.1 (CC-BY-4.0): Multiple-Choice, Formal-Logic, Economics,
                Code-Concepts, Unconditional-Algorithmic; first parquet of each config, up to N rows; chat markers removed
                (documents containing "<think>", "User:", "Assistant:", "<|" are dropped); for the MC config the
                "Answer: X" letter histogram is measured and a 400-item sample is answered blind by DeepSeek (subset
                rejected if > 5% disagree; Formal-Logic and Economics MC-style items the same when they carry an
                "Answer: X" line)
tbr_m39         MegaScience/TextbookReasoning (CC-BY-NC-SA-4.0): question + reasoning answer; kept only if the answer's
                final \\boxed{} equals reference_answer (normalized text or math-verify); boxed wrapper rewritten as
                "The answer is: X"; 400-item blind sample (DeepSeek answers the question; agreement with the reference)
usage: spec39.py spec <N> | tbr <N>"""
import os, sys, re, json, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/mathlibs'); sys.path.insert(0, '/opt/t18/weak')
from m39lib import finalize
BAD = re.compile(r'<think>|</think>|^\s*(User|Assistant|System)\s*:|<\|', re.M)
ANS = re.compile(r'(?m)^Answer:\s*\(?([A-J])\)?\s*$')
def blind_mc(texts, tag, n=400):
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    rng = random.Random(tag); smp = rng.sample(texts, min(n, len(texts)))
    def one(t):
        m = ANS.search(t)
        if not m: return None
        q = t[:m.start()].strip()
        out = chat([{'role': 'user', 'content': q + '\nAnswer with the letter of the correct option only.'}], f'spec_blind_{tag}', max_tokens=3)
        g = re.search(r'[A-J]', out or ''); return bool(g) and g.group(0) == m.group(1)
    with ThreadPoolExecutor(16) as ex: R = [x for x in ex.map(one, smp) if x is not None]
    rate = 100 * (1 - sum(R) / max(1, len(R))); print('SPEC blind', tag, 'n', len(R), 'disagree %.1f%%' % rate, 'spent $%.3f' % spent(), flush=True)
    return rate, len(R)
def spec(N):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, HfApi
    for cfg in ('Multiple-Choice', 'Formal-Logic', 'Economics', 'Code-Concepts', 'Unconditional-Algorithmic'):
        fs = sorted(f.path for f in HfApi().list_repo_tree('nvidia/Nemotron-Pretraining-Specialized-v1.1', repo_type='dataset', path_in_repo=f'Nemotron-Pretraining-{cfg}') if f.path.endswith('.parquet'))
        p = hf_hub_download('nvidia/Nemotron-Pretraining-Specialized-v1.1', fs[0], repo_type='dataset')
        t = pq.read_table(p, columns=['text']).slice(0, N).column('text').to_pylist(); C = collections.Counter(rows=len(t))
        keep = []
        for x in t:
            if not x or BAD.search(x): C['chat_markup'] += 1; continue
            x = x.replace('**', '').strip()
            keep.append(x)
        lh = collections.Counter(m.group(1) for x in keep for m in [ANS.search(x)] if m)
        C['with_answer_letter'] = sum(lh.values())
        rate = None
        if C['with_answer_letter'] > 200:
            rate, n = blind_mc([x for x in keep if ANS.search(x)], cfg)
            C['blind_disagree_pct'] = round(rate, 2)
        print('SPEC', cfg, json.dumps(dict(C)), 'letters', dict(sorted(lh.items())), flush=True)
        if rate is not None and rate > 5: print('SPEC REJECT', cfg, 'blind disagreement above 5%', flush=True); continue
        name = 'spec_' + cfg.lower().replace('-', '') + '_m39'
        finalize(name, [{'text': x, 'qs': [ANS.split(x)[0][-600:]] if ANS.search(x) else [], 'label': (ANS.search(x).group(1) if ANS.search(x) else None)} for x in keep])
def norm(s): return re.sub(r'[\s$]|\\text\{|\\mathrm\{|\}|\\,|\\!', '', s or '').lower().rstrip('.')
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; out = []
    while j < len(s) and d:
        ch = s[j]; d += (ch == '{') - (ch == '}')
        if d: out.append(ch)
        j += 1
    return ''.join(out) if d == 0 else None
def tbr_ok(a):
    ans, ref = a
    b = boxed(ans)
    if b is None or not ref: return False
    if norm(b) == norm(ref): return True
    try:
        from math_verify import parse, verify
        return bool(verify(parse('$' + ref.strip('$') + '$'), parse('$' + b + '$')))
    except Exception: return False
def tbr(N):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from multiprocessing import Pool
    p = hf_hub_download('MegaScience/TextbookReasoning', 'data/train-00000-of-00001.parquet', repo_type='dataset')
    rows = pq.read_table(p).to_pylist(); random.Random(39).shuffle(rows); rows = rows[:N]; C = collections.Counter(rows=len(rows))
    with Pool(24, maxtasksperchild=500) as P: ok = P.map(tbr_ok, [(r['answer'], r['reference_answer']) for r in rows], chunksize=64)
    keep = [r for r, k in zip(rows, ok) if k]; C['answer_matches_reference'] = len(keep)
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    smp = random.Random(3).sample(keep, min(400, len(keep)))
    def judge(r):
        out = chat([{'role': 'user', 'content': f"Question: {r['question']}\nReference answer: {r['reference_answer']}\nIs the reference answer correct? Reply yes or no only."}], 'tbr_judge', max_tokens=3)
        return (out or '').strip().lower().startswith('yes')
    with ThreadPoolExecutor(16) as ex: J = list(ex.map(judge, smp))
    C['judge_sample'] = len(J); C['judge_wrong_pct'] = round(100 * (1 - sum(J) / max(1, len(J))), 2)
    sub = collections.Counter(r['subject'] for r in keep)
    print('TBR', json.dumps(dict(C)), 'subjects', dict(sub.most_common(12)), 'spent $%.3f' % spent(), flush=True)
    if C['judge_wrong_pct'] > 5: print('TBR REJECT judge wrong above 5%', flush=True); return
    docs = []
    for r in keep:
        a = re.sub(r'\$?\\boxed\{(?:\\text\{)?(.*?)\}?\}\$?\s*$', lambda m: 'The answer is: ' + m.group(1), r['answer'].strip())
        docs.append({'text': f"Question: {r['question'].strip()}\nAnswer: {a}", 'qs': [r['question']]})
    finalize('tbr_m39', docs)
def specb(N):
    """spec_multiplechoice_m39b: the MC config had gold letters A 16 / B 34 / C 35 / D 14% (blind disagreement 3.0%, accepted);
    options cannot be reshuffled (explanations name the letters), so N rows are read and an EQUAL number per gold letter is kept"""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, HfApi
    fs = sorted(f.path for f in HfApi().list_repo_tree('nvidia/Nemotron-Pretraining-Specialized-v1.1', repo_type='dataset', path_in_repo='Nemotron-Pretraining-Multiple-Choice') if f.path.endswith('.parquet'))
    t = pq.read_table(hf_hub_download('nvidia/Nemotron-Pretraining-Specialized-v1.1', fs[0], repo_type='dataset'), columns=['text']).slice(0, N).column('text').to_pylist()
    by = collections.defaultdict(list)
    for x in t:
        if not x or BAD.search(x): continue
        m = ANS.search(x)
        if m: by[m.group(1)].append(x.replace('**', '').strip())
    n = min(len(v) for k, v in by.items() if k in 'ABCD'); keep = []
    for L in 'ABCD': keep += by[L][:n]
    print('SPECB letters before', {k: len(v) for k, v in sorted(by.items())}, 'kept per letter', n, flush=True)
    finalize('spec_multiplechoice_m39b', [{'text': x, 'qs': [ANS.split(x)[0][-600:]], 'label': ANS.search(x).group(1)} for x in keep])
if __name__ == '__main__':
    {'spec': spec, 'tbr': tbr, 'specb': specb}[sys.argv[1]](int(sys.argv[2]))
    print('SPEC39_DONE', sys.argv[1], flush=True)
