#!/usr/bin/env python3
"""Milestone eval of the frontier benchmarks (every 5,000 steps and at phase ends; not the per-1000 subset).

  gpqa_diamond, supergpqa    MMLU-Pro-style letters, 5-shot (MMLU-Pro validation exemplars), letter scored from one forward
  hle                        text-only items: multiple choice by letter, exact-match by short greedy answer (0-shot)
  simpleqa                   5-shot "Question/Answer" (TriviaQA train exemplars), normalized exact and contains match
  aime_2025/2026, hmmt_*     lm-eval minerva 4-shot, greedy; answer from "final answer is $X$" or the last \\boxed{}
  bbeh                       0-shot "Let's think step by step", answer after "The answer is:", BBEH-style fuzzy match
  livecodebench              LCB code-generation layout, greedy, public + private tests in the sandbox
  cruxeval_o / cruxeval_i    lm-eval's description + 2 shots, greedy, the predicted assertion is executed
  arc_agi2                   evaluation tasks whose prompt + answer fit the context, exact grid match
  ruler4k                    needle, multi-key needle and variable tracking at ~3.5K tokens (generated, seed fixed)
  (SciCode needs its numerical test data and is not run yet; MRCR and FrontierMath cannot run: see reports/frontier18_plan.md)

Every benchmark is reported on all items and on the clean subset: items with any hit in the training reels
(decon_scan18.py) removed. Items whose prompt plus answer budget exceed the 4,096-token context are counted, not run.
Prompts come from fmt18.py, the same layouts the format data uses. --control scores the gold answers through every
scorer without the model: each line must read 100%.

usage: eval_frontier18.py --ckpt X.pt --out X.json [--size small|full] [--tasks a,b] [--mem-frac F] [--batch 8]
       eval_frontier18.py --control --out ctl.json
"""
import argparse, ast, base64, collections, gc, glob, io, json, math, os, pickle, random, re, string, sys, time, zlib
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R); sys.path.insert(0, R + '/hf17')
import fmt18 as F

RAW, DEC = '/opt/evals17/decon18/raw', '/opt/evals17/decon18'
CTX = 4096
# worker 1's shard (frontier sets, then HLE) and worker 0's shard (all of them, scanned 2026-11-11 on its copy reels65_w0):
# an item is excluded from the clean subset if either shard contains it
SCANS = ['/opt/data17/decon_scan18.json', '/opt/data17/decon_scan18_hle.json', '/opt/data17/decon_scan18_w0.json']
# Per-item cost beside the trainer, measured on step 3000 (smoke run, 2026-11-10): letter-scored MC ~0.3 s, 24-token answers
# ~1 s, minerva math ~15 s per problem at 256 tokens (batch 4), BBEH ~30 s per item (long prompts run one at a time),
# LCB ~16 s at 384 tokens, CRUXEval ~2.5 s, ARC-AGI-2 ~90 s per test input (long outputs, one at a time), RULER ~6 s.
# The whole smoke run (3-20 items per task) took 1,477 s. "small" is sized to ~70 min on pod M; "full" needs a GPU of its own.
ALL_MATH = ('aime_2025', 'aime_2026', 'hmmt_feb_2025', 'hmmt_nov_2025', 'hmmt_feb_2026')
SIZES = dict(small=dict(gpqa_diamond=198, supergpqa=500, simpleqa=300, hle_mc=513, hle_exact=200, math=999, bbeh=1, lcb=60, crux=60, arc=4, ruler=20,
                        math_toks=384, bbeh_toks=384, lcb_toks=512, bbeh_max_prompt=2400, math_sets=('aime_2026', 'hmmt_nov_2025', 'hmmt_feb_2026')),
             smoke=dict(gpqa_diamond=20, supergpqa=20, simpleqa=20, hle_mc=20, hle_exact=20, math=3, bbeh=1, lcb=5, crux=10, arc=3, ruler=3,
                        math_toks=256, bbeh_toks=256, lcb_toks=384, bbeh_max_prompt=2400, math_sets=ALL_MATH),
             full=dict(gpqa_diamond=198, supergpqa=3000, simpleqa=4326, hle_mc=513, hle_exact=1645, math=999, bbeh=40, lcb=923, crux=800, arc=120, ruler=100,
                       math_toks=1024, bbeh_toks=768, lcb_toks=768, bbeh_max_prompt=CTX, math_sets=ALL_MATH))


# ----------------------------------------------------------------- test items and the clean subsets
def raw(name):
    return [json.loads(l) for l in open(f'{RAW}/{name}.jsonl')]


def flagged():
    """{benchmark: set of row indices in raw/<benchmark>.jsonl} with any hit in the training reels."""
    import fetch_decon18 as FD
    out = collections.defaultdict(set)
    for scan in SCANS:
        if not os.path.exists(scan):
            continue
        d = json.load(open(scan)); gl = []                    # rebuild the scanner's item numbering: files in its order, lines >= 20 chars
        for n in d['names']:
            rows = raw(n) if os.path.exists(f'{RAW}/{n}.jsonl') else []
            lines = open(f'{DEC}/{n}.txt', errors='ignore').read().splitlines()
            kept = [i for i, l in enumerate(lines) if len(l) >= 20]
            if rows and len(lines) == len([r for r in rows if len(FD.line(r)) >= 20]):
                rowidx = [i for i, r in enumerate(rows) if len(FD.line(r)) >= 20]
            else:
                rowidx = kept
            gl += [(n, rowidx[k]) for k in range(len(kept))]
        items = [i for v in d['hit_items'].values() for i in v] if 'hit_items' in d else [f['item'] for f in d['flagged']]
        for it in items:                                          # hit_items is complete; 'flagged' stops at 3,000 documents
            n, i = gl[it]
            out[n].add(i)
    return out


# ----------------------------------------------------------------- scoring helpers (pure functions, used by --control too)
def norm_text(s):
    s = str(s).lower().strip()
    s = ''.join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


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


def math_answer(gen):
    m = re.search(r'[Ff]inal [Aa]nswer: The final answer is (.*?)\. I hope it is correct', gen)
    if m:
        return m.group(1).strip().strip('$').strip()
    return last_boxed(gen)


def norm_math(s):
    if s is None:
        return None
    s = str(s).strip().strip('$').strip()
    for a, b in (('\\left', ''), ('\\right', ''), ('\\!', ''), ('\\,', ''), ('\;', ''), ('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'),
                 ('^{\\circ}', ''), ('^\\circ', ''), ('\\%', ''), ('%', ''), ('\\text{ }', ''), (' ', ''), ('{,}', ','), ('\\$', '')):
        s = s.replace(a, b)
    s = re.sub(r'\\text\{(.*?)\}', r'\1', s)
    s = re.sub(r'\\mathrm\{(.*?)\}', r'\1', s)
    s = s.rstrip('.')
    if re.fullmatch(r'-?\d{1,3}(,\d{3})+', s):
        s = s.replace(',', '')
    if re.fullmatch(r'-?\d+\.0+', s):
        s = s.split('.')[0]
    return s


def bbeh_pred(gen):
    m = re.findall(r'[Tt]he answer is:?\s*(.+)', gen)
    return m[-1].strip().splitlines()[0].strip() if m else None


def bbeh_match(pred, ref):
    """Close to BBEH's fuzzy match: case, surrounding quotes / brackets / final period, (a) vs a, numeric equality."""
    if pred is None:
        return False
    p, r = str(pred).strip().lower(), str(ref).strip().lower()
    p = p.strip('*`"\' ').rstrip('.').strip()
    if p == r:
        return True
    if len(p) == 3 and p[0] == '(' and p[-1] == ')':
        p = p[1]
    if len(r) == 3 and r[0] == '(' and r[-1] == ')':
        r = r[1]
    if p == r or p.strip('[]') == r.strip('[]'):
        return True
    try:
        return abs(float(p) - float(r)) < 1e-6
    except ValueError:
        return norm_text(p) == norm_text(r) and norm_text(r) != ''


def crux_extract(gen):
    m = re.search(r'assert\s+(.*?)\s*(?:\[/ANSWER\]|$)', gen.strip(), re.S)
    return m.group(1).strip().splitlines()[0].strip() if m else None


# ----------------------------------------------------------------- model wrapper
class LM:
    def __init__(s, ckpt, cfg, tokp, batch):
        import torch
        from transformers import PreTrainedTokenizerFast
        from lm_eval17 import build_direct
        s.torch = torch
        s.tok = PreTrainedTokenizerFast(tokenizer_file=tokp, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
        s.bos = s.tok.convert_tokens_to_ids('<|eot|>'); s.batch = batch
        torch.backends.cuda.enable_cudnn_sdp(False)
        s.model = build_direct(ckpt, cfg)

    def ids(s, text):
        return [s.bos] + s.tok.encode(text, add_special_tokens=False)

    def _pad(s, seqs):
        T = max(len(x) for x in seqs); t = s.torch
        inp = t.full((len(seqs), T), s.bos, dtype=t.long); att = t.zeros((len(seqs), T), dtype=t.long)
        for i, x in enumerate(seqs):
            inp[i, T - len(x):] = t.tensor(x); att[i, T - len(x):] = 1
        return inp.cuda(), att.cuda()

    def _batches(s, items, fn, batch):
        out, i, b = [], 0, batch
        while i < len(items):
            try:
                out += fn(items[i:i + b]); i += b
            except s.torch.OutOfMemoryError:
                if b == 1:
                    raise
                b = max(1, b // 2); gc.collect(); s.torch.cuda.empty_cache(); print('FRONTIER18_OOM retry with batch', b, flush=True)
        return out

    def letters(s, prompts, n_opts):
        """log-probabilities of ' A', ' B', ... after each prompt (one forward, last position only)."""
        lid = [s.tok.encode(' ' + c, add_special_tokens=False)[0] for c in F.L]
        assert len(set(lid)) == len(lid), 'letter tokens collide'
        def fn(chunk):
            inp, att = s._pad([s.ids(p) for p, _ in chunk])
            with s.torch.no_grad():
                lg = s.model(input_ids=inp, attention_mask=att, logits_to_keep=1).logits[:, -1].float()
            return [s.torch.log_softmax(lg[j, lid[:k]], -1).tolist() for j, (_, k) in enumerate(chunk)]
        return s._batches(list(zip(prompts, n_opts)), fn, s.batch)

    def generate(s, prompts, max_new, stops, batch=None):
        def fn(chunk):
            inp, att = s._pad([s.ids(p) for p in chunk])
            with s.torch.no_grad():
                y = s.model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=False, pad_token_id=s.bos,
                                     eos_token_id=s.bos, stop_strings=stops, tokenizer=s.tok)
            res = []
            for j in range(y.shape[0]):
                t = s.tok.decode(y[j, inp.shape[1]:], skip_special_tokens=True)
                cut = min([t.find(x) for x in stops if x in t] or [len(t)]); res.append(t[:cut])
            return res
        return s._batches(prompts, fn, batch or s.batch)

    def ntok(s, text):
        return len(s.ids(text))


class Gold:
    """--control: answers every request with the gold answer, so each scorer must reach 100%."""
    def __init__(s):
        s.queue = []

    def ntok(s, text):
        return len(text) // 4


# ----------------------------------------------------------------- tasks: each returns (rows, per-item records)
def summarize(name, recs, bad, extra=None):
    def agg(rs):
        n = len(rs)
        return dict(n=n, score=round(100 * sum(r['ok'] for r in rs) / n, 2) if n else None)
    full = agg(recs); clean = agg([r for r in recs if r['idx'] not in bad])
    if os.environ.get('KF_FRONTIER_ITEMS'):                   # per-item records (index, right/wrong, picked and gold option) for error analysis
        with open(os.environ['KF_FRONTIER_ITEMS'], 'a') as f:
            for r in recs: f.write(json.dumps(dict(task=name, **r), ensure_ascii=False, default=str) + '\n')
    return dict(full=full, clean=clean, excluded_flagged=len([r for r in recs if r['idx'] in bad]), **(extra or {}))


def mmlupro_shots(k=5):
    from hf17load import ld
    val = list(ld('TIGER-Lab/MMLU-Pro', None, 'validation'))
    pick = [r for r in val if r['category'] in ('physics', 'chemistry', 'biology', 'engineering', 'math')][:k]
    return F.MCQ_HEADER + ''.join(F.mcq(r['question'], r['options'], F.L[r['answer_index']]) + '\n\n' for r in pick)


def mc_task(lm, name, items, shots, ctl):
    """items: (idx, question, options, gold_letter_index)."""
    prompts, keep = [], []
    for it in items:
        p = shots + F.mcq(it[1], it[2])
        if lm.ntok(p) + 2 <= CTX:
            prompts.append(p); keep.append(it)
    if ctl:
        lps = [[0.0 if j == it[3] else -9.0 for j in range(len(it[2]))] for it in keep]
    else:
        lps = lm.letters(prompts, [len(it[2]) for it in keep])
    recs = []
    for it, lp in zip(keep, lps):
        pr = [math.exp(x) for x in lp]
        recs.append(dict(idx=it[0], ok=int(max(range(len(lp)), key=lambda j: lp[j]) == it[3]), p_gold=pr[it[3]], pred=max(range(len(lp)), key=lambda j: lp[j]), gold=it[3], n=len(lp), lp=[round(x, 3) for x in lp]))
    return recs, len(items) - len(keep)


def t_gpqa(lm, size, bad, ctl, rng):
    import csv
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open('/opt/evals17/gpqa/gpqa_diamond.csv', newline='')))[:size['gpqa_diamond']]
    items = []
    for i, r in enumerate(rows):
        opts = [r['Correct Answer'], r['Incorrect Answer 1'], r['Incorrect Answer 2'], r['Incorrect Answer 3']]
        perm = list(range(4)); random.Random(1000 + i).shuffle(perm)
        items.append((i, r['Question'], [opts[p] for p in perm], perm.index(0)))
    recs, skipped = mc_task(lm, 'gpqa', items, '' if ctl else mmlupro_shots(), ctl)
    return summarize('gpqa_diamond', recs, bad.get('gpqa', set()), dict(too_long=skipped, chance=25.0, p_gold=round(sum(r['p_gold'] for r in recs) / max(1, len(recs)), 4)))


def t_supergpqa(lm, size, bad, ctl, rng):
    from hf17load import ld
    rows = list(ld('m-a-p/SuperGPQA', None, 'train'))
    idx = sorted(rng.sample(range(len(rows)), min(size['supergpqa'], len(rows))))
    items = [(i, rows[i]['question'], rows[i]['options'], F.L.index(rows[i]['answer_letter'])) for i in idx]
    recs, skipped = mc_task(lm, 'supergpqa', items, '' if ctl else mmlupro_shots(), ctl)
    by = collections.defaultdict(list)
    for r, i in zip(recs, [it[0] for it in items]):
        by[rows[i]['difficulty']].append(r['ok'])
    return summarize('supergpqa', recs, set(), dict(too_long=skipped, chance=10.0, by_difficulty={k: round(100 * sum(v) / len(v), 2) for k, v in by.items()}))


def t_simpleqa(lm, size, bad, ctl, rng):
    from hf17load import ld
    rows = raw('simpleqa'); idx = sorted(rng.sample(range(len(rows)), min(size['simpleqa'], len(rows))))
    tq = list(ld('mandarjoshi/trivia_qa', 'rc.nocontext', 'train'))[:5]
    shots = ''.join(F.simpleqa(r['question'].rstrip('?') + '?', r['answer']['value']) + '\n\n' for r in tq)
    prompts = [shots + F.simpleqa(rows[i]['problem']) for i in idx]
    gens = [rows[i]['answer'] for i in idx] if ctl else lm.generate(prompts, 24, ['\n'])
    recs = []
    for i, g in zip(idx, gens):
        a, p = norm_text(rows[i]['answer']), norm_text(g)
        recs.append(dict(idx=i, ok=int(p == a), contains=int(bool(a) and a in p)))
    out = summarize('simpleqa', recs, bad.get('simpleqa', set()))
    out['contains_match'] = round(100 * sum(r['contains'] for r in recs) / max(1, len(recs)), 2)
    out['note'] = 'exact match after normalization; the official grader is an LLM judge'
    return out


def t_hle(lm, size, bad, ctl, rng):
    rows = raw('hle'); text = [i for i, r in enumerate(rows) if not r['has_image']]
    mc = [i for i in text if rows[i]['answer_type'] == 'multipleChoice'][:size['hle_mc']]
    ex = [i for i in text if rows[i]['answer_type'] == 'exactMatch']; ex = sorted(rng.sample(ex, min(size['hle_exact'], len(ex))))
    items, nolet = [], 0
    for i in mc:
        q = rows[i]['question']; lets = re.findall(r'^\s*([A-P])[.)]\s', q, re.M)
        n = len(lets) if lets and lets == list(F.L[:len(lets)]) else 0
        a = rows[i]['answer'].strip()[:1]
        if n < 2 or a not in F.L[:n]:
            nolet += 1; continue
        items.append((i, q, [], F.L.index(a), n))
    prompts = [F.hle_mc(it[1]) for it in items]
    keep = [(it, p) for it, p in zip(items, prompts) if lm.ntok(p) + 2 <= CTX]
    if ctl:
        lps = [[0.0 if j == it[3] else -9.0 for j in range(it[4])] for it, _ in keep]
    else:
        lps = lm.letters([p for _, p in keep], [it[4] for it, _ in keep])
    rmc = [dict(idx=it[0], ok=int(max(range(len(lp)), key=lambda j: lp[j]) == it[3]), pred=max(range(len(lp)), key=lambda j: lp[j]), gold=it[3], n=len(lp), lp=[round(x, 3) for x in lp]) for (it, _), lp in zip(keep, lps)]
    pe = [(i, F.hle_exact(rows[i]['question'])) for i in ex]; pe = [(i, p) for i, p in pe if lm.ntok(p) + 48 <= CTX]
    gens = [rows[i]['answer'] for i, _ in pe] if ctl else lm.generate([p for _, p in pe], 48, ['\n'])
    def same(g, ans):                                          # answers made only of symbols (e.g. a formula) compare unnormalized
        return norm_text(g) == norm_text(ans) if norm_text(ans) else ' '.join(str(g).split()).lower() == ' '.join(str(ans).split()).lower()
    rex = [dict(idx=i, ok=int(same(g, rows[i]['answer'])), gen=str(g)[:200], ans=str(rows[i]['answer'])[:120], cat=rows[i].get('category')) for (i, _), g in zip(pe, gens)]
    b = bad.get('hle', set())
    return dict(multiple_choice=summarize('hle_mc', rmc, b, dict(no_parsable_letters=nolet)), exact_match=summarize('hle_exact', rex, b),
                all=summarize('hle', rmc + rex, b), note='text-only items; exact match after normalization (the official grader is an LLM judge)')


def minerva_shots():
    import lm_eval
    src = open(os.path.join(os.path.dirname(lm_eval.__file__), 'tasks', 'minerva_math', 'utils.py')).read()
    fn = next(f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef) and f.name == 'list_fewshot_samples')
    return ''.join(F.comp_math(d['problem']) + ' ' + d['solution'] + '\n\n' for d in ast.literal_eval(fn.body[0].value))


def t_math(lm, size, bad, ctl, rng):
    shots = '' if ctl else minerva_shots(); out = {}
    for name in size['math_sets']:                             # small: the contests without any hit in the training reels
        rows = raw(name)[:size['math']]
        prompts = [shots + F.comp_math(r['problem']) for r in rows]
        gens = [f" x\nFinal Answer: The final answer is ${r['answer']}$. I hope it is correct." for r in rows] if ctl else lm.generate(prompts, size['math_toks'], ['Problem:'])
        recs = [dict(idx=i, ok=int(norm_math(math_answer(g)) == norm_math(r['answer'])), pred=norm_math(math_answer(g))) for i, (r, g) in enumerate(zip(rows, gens))]
        out.setdefault('_samples', {})[name] = [dict(gold=str(r['answer']), pred=x['pred'], tail=g[-240:]) for r, g, x in list(zip(rows, gens, recs))[:3]]
        out[name] = summarize(name, recs, bad.get(name, set()), dict(answered=sum(r['pred'] is not None for r in recs)))
    return out


def t_bbeh(lm, size, bad, ctl, rng):
    rows = raw('bbeh'); by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r['task']].append(i)
    pick, too_long = [], 0
    for t, ix in sorted(by.items()):
        cand = [i for i in ix if lm.ntok(F.bbeh(rows[i]['input'])) + size['bbeh_toks'] <= min(CTX, size['bbeh_max_prompt'] + size['bbeh_toks'])]
        too_long += len(ix) - len(cand); pick += rng.sample(cand, min(size['bbeh'], len(cand)))
    pick.sort()
    gens = [f" so. The answer is: {rows[i]['target']}" for i in pick] if ctl else lm.generate([F.bbeh(rows[i]['input']) for i in pick], size['bbeh_toks'], ['\nQ:'])
    recs = [dict(idx=i, ok=int(bbeh_match(bbeh_pred(g), rows[i]['target'])), task=rows[i]['task'], answered=bbeh_pred(g) is not None) for i, g in zip(pick, gens)]
    samples = [dict(task=rows[i]['task'], target=rows[i]['target'], pred=bbeh_pred(g), tail=g[-300:]) for i, g in list(zip(pick, gens))[:6]]
    per = collections.defaultdict(list)
    for r in recs:
        per[r['task']].append(r['ok'])
    acc = {t: 100 * sum(v) / len(v) for t, v in per.items()}
    hm = len(acc) / sum(1 / (a + 1) for a in acc.values()) - 1 if acc else None    # BBEH's harmonic mean with +1 smoothing
    return summarize('bbeh', recs, bad.get('bbeh', set()), dict(too_long_for_context=too_long, tasks=len(acc), harmonic_mean=round(hm, 2) if hm is not None else None, answered=sum(r['answered'] for r in recs), samples=samples,
                                                             per_task={t: round(a, 1) for t, a in sorted(acc.items())}))


class NoGlobals(pickle.Unpickler):
    def find_class(s, module, name):
        raise pickle.UnpicklingError('refusing to load objects from a dataset pickle')


def lcb_rows():
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f.rfilename for f in HfApi().dataset_info('livecodebench/code_generation_lite').siblings if f.rfilename.endswith('.jsonl'))
    out = {}
    for fn in files:
        for l in open(hf_hub_download('livecodebench/code_generation_lite', fn, repo_type='dataset')):
            r = json.loads(l); out[r['question_id']] = r
    return out


def lcb_tests(r):
    pub = json.loads(r['public_test_cases'])
    priv = r['private_test_cases']
    try:
        priv = json.loads(priv)
    except Exception:
        priv = json.loads(NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(priv.encode('utf-8'))))).load())
    meta = json.loads(r.get('metadata') or '{}')
    return pub + priv, meta.get('func_name')


def lcb_row(uid, code, tests, func):
    """pt_exec row: the program runs once per test, stdin fed and stdout compared line by line (or, for LeetCode problems,
    Solution().<func>(*args) compared with the expected value). Tests are split into 3 groups (pt_exec needs >= 3)."""
    def one(t):
        if func:
            return (f"_g = {{}}\nexec(compile(_SRC, 'solution', 'exec'), _g)\nimport json as _j\n_a = [_j.loads(x) for x in {t['input']!r}.split('\\n')]\n"
                    f"_r = getattr(_g['Solution'](), {func!r})(*_a)\nassert _r == _j.loads({t['output']!r})\n")
        return (f"import io as _io, sys as _s, contextlib as _c\n_o = _io.StringIO(); _s.stdin = _io.StringIO({t['input']!r})\n"
                f"with _c.redirect_stdout(_o):\n    exec(compile(_SRC, 'solution', 'exec'), {{'__name__': '__main__'}})\n"
                f"assert [l.strip() for l in _o.getvalue().strip().splitlines()] == [l.strip() for l in {t['output']!r}.strip().splitlines()]\n")
    groups = [tests[i::3] for i in range(3)]
    head = f"_SRC = {code!r}\n"
    return dict(uid=uid, code=head, tests=[''.join(one(t) for t in g) or 'assert True' for g in groups], site=True, cpu=60, mem_gb=2, wall=120)


def t_lcb(lm, size, bad, ctl, rng):
    from eval18 import run_tests
    rows = raw('livecodebench6'); full = lcb_rows(); b = bad.get('livecodebench6', set())
    clean = [i for i in range(len(rows)) if i not in b]
    clean.sort(key=lambda i: rows[i]['contest_date'], reverse=True)            # newest first: the furthest from the data
    pick = sorted(clean[:size['lcb']]) + sorted(rng.sample(sorted(b), min(len(b), max(0, size['lcb'] // 10))))
    items, too_long = [], 0
    for i in pick:
        r = full[rows[i]['question_id']]; tests, func = lcb_tests(r)
        p = F.lcb(r['question_content'], r['starter_code'])
        if lm.ntok(p) + size['lcb_toks'] > CTX:
            too_long += 1; continue
        items.append((i, p, tests, func))
    if ctl:
        # no reference solutions in LCB: control = a program that is right by construction for a synthetic test of each kind
        codes = ['print(sum(map(int, input().split())))', 'class Solution:\n    def f(self, a, b):\n        return a + b']
        rows_ = [lcb_row('ctl_stdin', codes[0], [dict(input='2 3', output='5')] * 3, None), lcb_row('ctl_call', codes[1], [dict(input='2\n3', output='5')] * 3, 'f'),
                 lcb_row('ctl_wrong', 'print(6)', [dict(input='2 3', output='5')] * 3, None)]
        st = run_tests(rows_)
        ok = st == ['pass', 'pass', 'fail']
        return dict(full=dict(n=2, score=100.0 if ok else 0.0), clean=dict(n=2, score=100.0 if ok else 0.0), control_statuses=st,
                    decoded_items=len(items), tests_per_item_min=min(len(t) for _, _, t, _ in items) if items else 0)
    gens = lm.generate([p for _, p, _, _ in items], size['lcb_toks'], ['```'])
    st = run_tests([lcb_row(str(i), g, t, f) for (i, _, t, f), g in zip(items, gens)])
    recs = [dict(idx=i, ok=int(s == 'pass')) for (i, _, _, _), s in zip(items, st)]
    return summarize('livecodebench', recs, b, dict(too_long=too_long, newest_contest=rows[pick[0]]['contest_date'] if pick else None,
                                                     note='clean = no hit in the training reels; even that is an upper bound'))


def crux_shots(kind):
    import lm_eval
    src = open(os.path.join(os.path.dirname(lm_eval.__file__), 'tasks', 'cruxeval', 'utils.py')).read()
    names = [f.name for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)]
    for cand in (f'list_fewshot_samples_{kind}', 'list_fewshot_samples'):
        if cand in names:
            fn = next(f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef) and f.name == cand)
            return ast.literal_eval(fn.body[0].value)
    raise RuntimeError('cruxeval few-shot samples not found')


def t_crux(lm, size, bad, ctl, rng):
    from hf17load import ld
    from eval18 import run_tests
    rows = list(ld('cruxeval-org/cruxeval', None, 'test')); idx = sorted(rng.sample(range(len(rows)), min(size['crux'], len(rows))))
    out = {}
    for kind in ('output', 'input'):
        desc = F.CRUX_OUT_DESC if kind == 'output' else F.CRUX_IN_DESC
        try:
            sh = crux_shots(kind)
            head = desc + ''.join((F.crux_out(d['code'], d['input'], d['output']) if kind == 'output' else F.crux_in(d['code'], d['output'], d['input'])) + '\n\n' for d in sh)
        except Exception:
            head = desc
        prompts = [head + (F.crux_out(rows[i]['code'], rows[i]['input']) if kind == 'output' else F.crux_in(rows[i]['code'], rows[i]['output'])) for i in idx]
        if ctl:
            gens = [f"assert f({rows[i]['input']}) == {rows[i]['output']}\n[/ANSWER]" for i in idx]
        else:
            gens = lm.generate(prompts, 96, ['[/ANSWER]'])
        tests = []
        for i, g in zip(idx, gens):
            a = crux_extract(g) or 'False'
            if kind == 'output':                                   # the predicted output must equal f(input): run the code, check the literal
                m = re.match(r'f\((.*)\)\s*==\s*(.+)$', a)
                t = f"assert f({rows[i]['input']}) == {m.group(2) if m else 'object()'}" if m else 'assert False'
            else:                                                  # any input that produces the given output counts
                m = re.match(r'f\((.*)\)\s*==', a)
                t = f"assert f({m.group(1)}) == {rows[i]['output']}" if m else 'assert False'
            tests.append(dict(uid=str(i), code=rows[i]['code'], tests=[t, 'assert True', 'assert True'], cpu=10, wall=20))
        st = run_tests(tests)
        recs = [dict(idx=i, ok=int(s == 'pass')) for i, s in zip(idx, st)]
        out[f'cruxeval_{kind[0]}'] = summarize('crux', recs, set())
    return out


def t_arc(lm, size, bad, ctl, rng):
    from hf17load import ld
    rows = list(ld('arc-agi-community/arc-agi-2', None, 'test')); items, too_long = [], 0
    for i, r in enumerate(rows):
        for k, q in enumerate(r['question']):
            p = F.arc(r['fewshots'], q['input']); ans = F.grid(q['output'])
            need = lm.ntok(p) + lm.ntok(ans) + 8
            if need > CTX:
                too_long += 1; continue
            items.append((i, k, p, q['output'], lm.ntok(ans) + 8))
    items = items[:size['arc']]
    if ctl:
        gens = [F.grid(o) + '\n' for _, _, _, o, _ in items]
    else:
        gens = []
        for _, _, p, _, n in items:                                 # different output lengths: one at a time keeps the budget exact
            gens += lm.generate([p], n, ['\n\n'], batch=1)
    recs = [dict(idx=i, ok=int(F.parse_grid(g) == [list(map(int, row)) for row in o])) for (i, _, _, o, _), g in zip(items, gens)]
    return summarize('arc_agi2', recs, set(), dict(test_inputs_too_long=too_long, test_inputs_total=sum(len(r['question']) for r in rows)))


def ruler_items(rng, n, target_tokens=3400):
    noise = 'The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. '
    words = ['apple', 'river', 'stone', 'cloud', 'tiger', 'maple', 'ocean', 'piano', 'rocket', 'garden', 'silver', 'forest', 'candle', 'planet']
    out = []
    reps = target_tokens // 22
    for j in range(n):
        key = f"{rng.choice(words)}-{rng.choice(words)}-{rng.randint(10, 99)}"; val = str(rng.randint(1000000, 9999999))
        hay = [noise] * reps; pos = rng.randint(0, reps - 1)
        hay.insert(pos, f"One of the special magic numbers for {key} is: {val}. ")
        out.append(('niah_single', F.RULER_NIAH.format(kind='numbers', one='number', context=''.join(hay), key=key), val))
        keys = [(f"{rng.choice(words)}-{rng.choice(words)}-{rng.randint(10, 99)}", str(rng.randint(1000000, 9999999))) for _ in range(6)]
        hay = [noise] * reps
        for kk, vv in keys:
            hay.insert(rng.randint(0, len(hay)), f"One of the special magic numbers for {kk} is: {vv}. ")
        kk, vv = keys[rng.randrange(6)]
        out.append(('niah_multikey', F.RULER_NIAH.format(kind='numbers', one='number', context=''.join(hay), key=kk), vv))
        names = [''.join(rng.choice(string.ascii_uppercase) for _ in range(5)) for _ in range(5)]; value = str(rng.randint(10000, 99999))
        chain = [f"VAR {names[0]} = {value}."] + [f"VAR {names[t]} = VAR {names[t - 1]}." for t in range(1, 5)]
        hay = [noise] * reps
        for t, c in enumerate(chain):
            hay.insert(rng.randint(0, len(hay)) if t else rng.randint(0, len(hay) // 2), c + ' ')
        out.append(('vt', F.RULER_VT.format(context=''.join(hay), value=value, n=5), ' '.join(names)))
    return out


def t_ruler(lm, size, bad, ctl, rng):
    items = ruler_items(random.Random(4096), size['ruler'])
    items = [it for it in items if lm.ntok(it[1]) + 32 <= CTX]
    gens = [' ' + it[2] + '.' for it in items] if ctl else lm.generate([it[1] for it in items], 32, ['\n'], batch=2)
    per = collections.defaultdict(list)
    for (kind, _, gold), g in zip(items, gens):
        if kind == 'vt':
            ok = all(v in g for v in gold.split())
        else:
            ok = gold in g
        per[kind].append(int(ok))
    return dict({k: dict(n=len(v), score=round(100 * sum(v) / len(v), 2)) for k, v in per.items()},
                mean=round(sum(100 * sum(v) / len(v) for v in per.values()) / len(per), 2) if per else None, note='generated at ~3.5K tokens, seed 4096')


TASKS = dict(gpqa_diamond=t_gpqa, supergpqa=t_supergpqa, simpleqa=t_simpleqa, hle=t_hle, math=t_math, bbeh=t_bbeh, livecodebench=t_lcb,
             cruxeval=t_crux, arc_agi2=t_arc, ruler4k=t_ruler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt'); ap.add_argument('--out', required=True); ap.add_argument('--size', default='small', choices=list(SIZES))
    ap.add_argument('--tasks', default=','.join(TASKS)); ap.add_argument('--cfg', default=R + '/kf7b65_cfg.json')
    ap.add_argument('--tok', default=R + '/tok17/bpe65536_r1.json'); ap.add_argument('--mem-frac', type=float, default=0)
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--control', action='store_true')
    a = ap.parse_args(); size = SIZES[a.size]; bad = flagged(); t0 = time.time()
    if a.control:
        lm = Gold()
    else:
        import torch
        if a.mem_frac:
            torch.cuda.set_per_process_memory_fraction(a.mem_frac)
        lm = LM(a.ckpt, a.cfg, a.tok, a.batch)
    step = int(re.search(r'step_(\d+)', a.ckpt).group(1)) if a.ckpt and re.search(r'step_(\d+)', a.ckpt) else None
    out = dict(ckpt=a.ckpt, step=step, size=a.size, control=a.control, flagged={k: len(v) for k, v in bad.items()}, results={}, seconds={}, errors={})
    for name in a.tasks.split(','):
        t1 = time.time()
        try:
            out['results'][name] = TASKS[name](lm, size, bad, a.control, random.Random(18))
        except Exception as e:
            import traceback
            out['errors'][name] = f'{type(e).__name__}: {e}'[:400]; print('FRONTIER18_TASK_FAILED', name, out['errors'][name], traceback.format_exc()[-600:], flush=True)
        out['seconds'][name] = round(time.time() - t1)
        print('FRONTIER18', name, json.dumps(out['results'].get(name))[:600], out['seconds'][name], 's', flush=True)
        json.dump(out, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
    out['seconds']['total'] = round(time.time() - t0)
    json.dump(out, open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
    print('FRONTIER18_DONE', round(time.time() - t0), 's errors', json.dumps(out['errors'])[:300], flush=True)


if __name__ == '__main__':
    main()
