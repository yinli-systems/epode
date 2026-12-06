#!/usr/bin/env python3
"""Remaining 3B raw downloads (/workspace/keyframe_data3b/raw) -> uint16 reels in /opt/data16/reels.

  pes2o16     dolmino peS2o papers (title + abstract + body), 1500..150000 characters
  se16        dolmino StackExchange question + accepted/top answer, answer score >= 2, 300..40000 characters
  nccmath16   Nemotron-CC-Math-v1 4plus (math web pages, LLM-cleaned LaTeX), >= 500 characters
  dmath16     dolmino math mid-training sets: MathCoder2 synthetic textbook text, TinyGSM-MIND dialogues, Tulu math,
              MetaMath (owm-filtered), arithmetic drills; the GSM8K and CodeSearchNet subsets are left out
  msol16_r1   verified long reasoning: Nemotron post-training math (DeepSeek-R1-0528, final \\boxed answer must equal
              metadata expected_answer) and OpenMathReasoning CoT/TIR (has_answer_extracted rows, one per problem per
              file); kept whole when <= 12000 characters, else the solution after </think> only
  msol16_sol  short solutions: OpenMathInstruct-2 MATH-style (\\boxed == expected_answer)
  msol16_gsm  OpenMathInstruct-2 GSM8K-style in the GSM8K template, 1 item per document
OpenMathInstruct-2, Nemotron math and OpenMathReasoning hold many solutions per problem: they go through a two-stage
pass (route by problem hash into 64 buckets, then keep the shortest 2 / 1 / 1 per problem across all files).
Every document goes through the 13-gram eval index and exact dedup (build_reels_v12.accept).
usage: build_raw16.py --raw DIR --out DIR --table T --tokenizer J --only a,b [--workers 96]
"""
import argparse, glob, gzip, io, json, os, re, shutil, subprocess, sys, time
from multiprocessing import Pool
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, '/opt/data14')
import build_reels_v12 as B
from build_hq15 import reasoning, split_think, norm, MAXC

SPOOL = '/opt/data16/spool'
DM = '/allenai__dolmino-mix-1124/data'


def jsonl(path, k=0, K=1):
    op = gzip.open(path, 'rt') if path.endswith('.gz') else open(path)
    with op as f:
        for i, l in enumerate(f):
            if i % K == k:
                try:
                    yield json.loads(l)
                except Exception:
                    continue


def parquet(path, cols=None):
    local = f'{SPOOL}/{os.getpid()}_{os.path.basename(path)}'
    shutil.copyfile(path, local)
    try:
        p = pq.ParquetFile(local)
        for g in range(p.num_row_groups):
            yield from p.read_row_group(g, columns=cols).to_pylist()
    finally:
        os.remove(local)


def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0:
        return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def same(a, b):
    a, b = norm(a).replace('dfrac', 'frac').replace('tfrac', 'frac'), norm(b).replace('dfrac', 'frac').replace('tfrac', 'frac')
    return bool(a) and a == b


# ------------------------------------------------------------ sources: job -> iterator of (domain, text)
def s_pes2o(path, k, K):
    for r in jsonl(path, k, K):
        t = r.get('text') or ''
        if 1500 <= len(t) <= 150000:
            yield 'pes2o16', t


def s_se(path, k, K):
    for r in jsonl(path, k, K):
        m, t = r.get('metadata') or {}, r.get('text') or ''
        if (m.get('answer_score') or 0) >= 2 and 300 <= len(t) <= 40000:
            yield 'se16', t


def s_nccmath(path, k, K):
    for r in parquet(path, ['text']):
        t = r['text'] or ''
        if len(t) >= 500:
            yield 'nccmath16', t


def s_dmath(path, k, K):
    for r in jsonl(path, k, K):
        t = (r.get('text') or '').strip()
        if 'tulu_math' in path and r.get('prompt') and not t.startswith(r['prompt'][:50]):
            t = r['prompt'].strip() + '\n\n' + t
        if 200 <= len(t) <= 40000:
            yield 'dmath16', t


def s_nemomath(path, k, K):
    for r in parquet(path, ['messages', 'metadata']):
        try:
            exp = json.loads(r['metadata']).get('expected_answer')
        except Exception:
            exp = None
        msgs = r['messages']
        if not exp or len(msgs) < 2 or msgs[-1]['role'] != 'assistant':
            continue
        q, a = msgs[0]['content'], msgs[-1]['content']
        _, final = split_think(a)
        b = boxed(final)
        if b is None or not same(b, exp):
            continue
        t = reasoning(q, a, exp)
        if t:
            yield 'msol16_r1', t, q


def s_omr(path, k, K):
    seen = set()
    for r in parquet(path, ['problem', 'problem_type', 'expected_answer', 'generated_solution']):
        if r['problem_type'] != 'has_answer_extracted' or r['problem'] in seen:
            continue
        t = reasoning(r['problem'], r['generated_solution'], r['expected_answer'])
        if t:
            seen.add(r['problem']); yield 'msol16_r1', t, r['problem']


def s_omi2(path, k, K):
    for r in parquet(path, ['problem', 'generated_solution', 'expected_answer', 'problem_source']):
        sol, ans = (r['generated_solution'] or '').strip(), str(r['expected_answer']).strip()
        if not sol or len(sol) > MAXC:
            continue
        b = boxed(sol)
        if b is None or not same(b, ans):
            continue
        if 'gsm8k' in (r['problem_source'] or ''):
            sol = re.sub(r'\\boxed\{([^{}]*)\}', r'\1', sol)
            yield 'msol16_gsm', f"Question: {r['problem'].strip()}\nAnswer: {sol}\n#### {ans}", r['problem']
        else:
            yield 'msol16_sol', f"Problem: {r['problem'].strip()}\n\nSolution:\n{sol}", r['problem']


def s_omi2orig(path, k, K):
    """OpenMathInstruct-2 rows whose problem is an ORIGINAL GSM8K or MATH training problem (problem_source 'gsm8k' /
    'math', reference answer from the human-labelled dataset), not the LLM-augmented ones (85% of problems, 30-65% wrong
    in the judge16b check). The generated solution must end in a boxed answer equal to the human reference."""
    for r in parquet(path, ['problem', 'generated_solution', 'expected_answer', 'problem_source']):
        src = r['problem_source'] or ''
        if src not in ('gsm8k', 'math'):
            continue
        sol, ans = (r['generated_solution'] or '').strip(), str(r['expected_answer']).strip()
        if not sol or len(sol) > MAXC:
            continue
        b = boxed(sol)
        if b is None or not same(b, ans):
            continue
        if src == 'gsm8k':
            sol = re.sub(r'\\boxed\{([^{}]*)\}', r'\1', sol)
            yield 'msol16o_gsm', f"Question: {r['problem'].strip()}\nAnswer: {sol}\n#### {ans}", r['problem']
        else:
            yield 'msol16o_sol', f"Problem: {r['problem'].strip()}\n\nSolution:\n{sol}", r['problem']


def jobs_for(name, raw):
    g = lambda p: sorted(f for f in glob.glob(f'{raw}/{p}', recursive=True) if '.cache' not in f)
    if name == 'pes2o':
        return [(s_pes2o, f, k, 12) for f in g(DM[1:] + '/pes2o/*.json.gz') for k in range(12)]
    if name == 'se':
        return [(s_se, f, k, 4) for f in g(DM[1:] + '/stackexchange/*.json.gz') for k in range(4)]
    if name == 'nccmath':
        return [(s_nccmath, f, 0, 1) for f in g('nvidia__Nemotron-CC-Math-v1/4plus/*.parquet')]
    if name == 'dmath':
        fs = []
        for sub in ('mathcoder2-synthmath', 'tinyGSM-MIND', 'tulu_math', 'metamath-owmfilter', 'dolmino_math_synth'):
            fs += [f for f in g(DM[1:] + f'/math/{sub}/**/*') if f.endswith(('.jsonl', '.jsonl.gz'))]
        return [(s_dmath, f, 0, 1) for f in fs]
    if name == 'nemomath':
        return [(s_nemomath, f, 0, 1) for f in g('nvidia__Nemotron-Post-Training-Dataset-v1/data/math-*.parquet')]
    if name == 'omr':
        return [(s_omr, f, 0, 1) for f in g('nvidia__OpenMathReasoning/data/*.parquet')]
    if name == 'omi2orig':
        return [(s_omi2orig, f, 0, 1) for f in g('nvidia__OpenMathInstruct-2/data/train-*.parquet')]
    if name == 'omi2':
        return [(s_omi2, f, 0, 1) for f in g('nvidia__OpenMathInstruct-2/data/train-*.parquet')]
    raise ValueError(name)


ROUTED = {'omi2': 2, 'omi2orig': 8, 'nemomath': 1, 'omr': 1}          # max documents per problem (shortest first), across all files
NB = 64


def pkey(p):
    import hashlib
    return hashlib.blake2b(re.sub(r'\s+', ' ', p.strip().lower()).encode(), digest_size=8).hexdigest()


def route(job):
    """stage 1 for ROUTED sources: write (problem key, domain, text) into NB bucket files by problem hash"""
    fn, path, k, K, out, tag = job
    stem = re.sub(r'[^\w.-]', '_', path.replace('/workspace/keyframe_data3b/raw/', ''))[-150:]
    marker = f'{out}/_done16/route_{tag}_{stem}'
    if os.path.exists(marker):
        return {}
    fh, n = {}, 0
    try:
        for dom, text, prob in fn(path, k, K):
            h = pkey(prob); b = int(h, 16) % NB
            if b not in fh:
                os.makedirs(f'{out}/_buckets/{tag}/{b:03d}', exist_ok=True)
                fh[b] = open(f'{out}/_buckets/{tag}/{b:03d}/{stem}.jsonl', 'w')
            fh[b].write(json.dumps(dict(p=h, d=dom, t=text)) + '\n'); n += 1
    except Exception as e:
        return {'_error': f'{path}: {type(e).__name__} {str(e)[:200]}'}
    finally:
        for f in fh.values():
            f.close()
    open(marker, 'w').write(str(n))
    return {'_routed': {'items': n}}


def reduce_bucket(job):
    """stage 2: keep the CAP shortest documents per problem, decontaminate, tokenize"""
    bdir, out, tag, cap = job
    by = {}
    for f in glob.glob(f'{bdir}/*.jsonl'):
        for l in open(f):
            r = json.loads(l); by.setdefault(r['p'], []).append((len(r['t']), r['d'], r['t']))
    st, streams, bufs, seen = {}, {}, {}, set()
    for p, docs in by.items():
        docs.sort()
        for _, dom, text in docs[:cap]:
            d = st.setdefault(dom, dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, seen=0, problems=0))
            d['seen'] += 1
            if not B.accept(text, d, seen):
                continue
            if dom not in streams:
                os.makedirs(f'{out}/{dom}', exist_ok=True)
                streams[dom] = open(f'{out}/{dom}/{tag}_b{os.path.basename(bdir)}.u16.tmp', 'wb'); bufs[dom] = []
            bufs[dom].append(text)
            if len(bufs[dom]) >= 256:
                B.flush(bufs[dom], streams[dom], [], d)
    for dom, f in streams.items():
        B.flush(bufs[dom], f, [], st[dom]); f.close(); os.replace(f.name, f.name[:-4])
    for dom in st:
        st[dom]['problems'] = len(by)
    return st


def init(tokenizer, table):
    B.setup(tokenizer, table, '', SPOOL)


def run(job):
    fn, path, k, K, out, tag = job
    stem = re.sub(r'[^\w.-]', '_', path.replace('/workspace/keyframe_data3b/raw/', '').replace('/opt/data16/rawlocal/', ''))[-150:]
    marker = f'{out}/_done16/{tag}_{stem}_{k}of{K}'
    if os.path.exists(marker):
        return {}
    st, streams, bufs, seen = {}, {}, {}, set()
    try:
        for dom, text in fn(path, k, K):
            d = st.setdefault(dom, dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, seen=0))
            d['seen'] += 1
            if not B.accept(text, d, seen):
                continue
            if dom not in streams:
                os.makedirs(f'{out}/{dom}', exist_ok=True)
                streams[dom] = open(f'{out}/{dom}/{tag}_{stem}_{k}of{K}.u16.tmp', 'wb'); bufs[dom] = []
            bufs[dom].append(text)
            if len(bufs[dom]) >= 256:
                B.flush(bufs[dom], streams[dom], [], d)
        for dom, f in streams.items():
            B.flush(bufs[dom], f, [], st[dom]); f.close()
            os.replace(f.name, f.name[:-4])
    except Exception as e:
        for f in streams.values():
            f.close(); os.remove(f.name)
        return {'_error': f'{path}: {type(e).__name__} {str(e)[:200]}'}
    open(marker, 'w').write(json.dumps(st))
    return st


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'table', 'tokenizer', 'only'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    os.makedirs(SPOOL, exist_ok=True); os.makedirs(f'{a.out}/_done16', exist_ok=True)
    for name in a.only.split(','):
        jobs = [(fn, p, k, K, a.out, name) for fn, p, k, K in jobs_for(name, a.raw)]
        if name in ('pes2o', 'se'):                  # split K ways: read one local copy, not K streams from /workspace
            loc = f'/opt/data16/rawlocal/{name}'; os.makedirs(loc, exist_ok=True)
            for p in sorted({j[1] for j in jobs}):
                dst = f'{loc}/{os.path.basename(p)}'
                if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(p)):
                    shutil.copyfile(p, dst + '.tmp'); os.replace(dst + '.tmp', dst)
            jobs = [(fn, f'{loc}/{os.path.basename(p)}', k, K, o, t) for fn, p, k, K, o, t in jobs]
        print('SOURCE', name, 'jobs', len(jobs), flush=True)
        tot, t0, errs = {}, time.time(), []
        with Pool(a.workers, initializer=init, initargs=(a.tokenizer, a.table)) as pool:
            if name in ROUTED:
                for st in pool.imap_unordered(route, jobs):
                    if '_error' in st:
                        errs.append(st['_error']); print('ERROR', st['_error'], flush=True)
                print('ROUTED', name, round(time.time() - t0), flush=True)
                jobs = [(d, a.out, name, ROUTED[name]) for d in sorted(glob.glob(f'{a.out}/_buckets/{name}/*'))]
                worker = reduce_bucket
            else:
                worker = run
            for i, st in enumerate(pool.imap_unordered(worker, jobs), 1):
                if '_error' in st:
                    errs.append(st['_error']); print('ERROR', st['_error'], flush=True); continue
                for dom, d in st.items():
                    t = tot.setdefault(dom, {})
                    for x, v in d.items():
                        t[x] = t.get(x, 0) + v
                if i % 20 == 0 or i == len(jobs):
                    print('PROGRESS', name, i, len(jobs), round(time.time() - t0), json.dumps(tot), flush=True)
        json.dump(dict(tot=tot, errors=errs), open(f'{a.out}/_done16/report_{name}.json', 'w'), indent=1)
        print('SOURCE_DONE', name, json.dumps(tot), 'errors', len(errs), flush=True)
    print('RAW16_DONE', flush=True)
