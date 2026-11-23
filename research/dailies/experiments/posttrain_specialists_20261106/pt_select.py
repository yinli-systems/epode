#!/usr/bin/env python3
"""Post-training data selection, stage 1 (CPU): hard filters, evaluation removal, near-duplicate removal.

Input: full_scan_v1 candidate shards. Output: one JSONL per task (chat, coder, math) under --out.
Every drop is counted by reason, so a filter that removes too much is visible.
Later stages: pt_exec.py runs code tests, pt_score.py scores with the base model, pt_pick.py picks by difficulty and diversity.
"""
import argparse, ast, collections, glob, hashlib, json, multiprocessing as mp, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_reels_v12 import ngrams

SHARDS = os.environ.get('KF_SHARDS', '/opt/omni-tide-20261102/data/posttrain_cpu_20261106/full_scan_v1/shards')
HOLDOUT = '/opt/omni-tide-20261102/data/posttrain_cpu_20261106/private_extended_holdout_v1/extended_holdout.jsonl'
TASK = dict(math='math', code='coder', general='chat', knowledge='chat')
MAX_RESPONSE = dict(chat=3072, coder=3072, math=3072)
IDENTITY = re.compile(r"\b(?:as an ai\b|as a language model|i'?m an ai\b|i am an ai\b|openai|chatgpt|gpt-[34]|claude|anthropic|gemini|qwen|deepseek|llama-?\d|my training data|knowledge cutoff)", re.I)
REFUSAL = re.compile(r"^\s*(?:i'?m sorry|sorry,|i cannot|i can'?t|i am unable|i'?m unable|unfortunately, i)", re.I)
WORDS = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)
PERMS, BANDS = 64, 8
KEEP_PER_CLUSTER = dict(math=4)
ROWS = PERMS // BANDS
RNG = np.random.default_rng(20261106)
MUL = RNG.integers(1, 2**61, PERMS, dtype=np.uint64) | np.uint64(1)
ADD = RNG.integers(0, 2**61, PERMS, dtype=np.uint64)


def repetitive(text):
    words = WORDS.findall(text.casefold())
    if len(words) < 120:
        return False
    chunks = [tuple(words[i:i + 8]) for i in range(0, len(words) - 7, 4)]
    return len(set(chunks)) / max(1, len(chunks)) < .75


def minhash(text):
    """64 permutations over word 5-shingles; identical-looking prompts collide in at least one band."""
    words = WORDS.findall(text.casefold())
    if len(words) < 5:
        words = words + ['_'] * (5 - len(words))
    h = np.fromiter((int.from_bytes(hashlib.blake2b(' '.join(words[i:i + 5]).encode(), digest_size=8).digest(), 'little')
                     for i in range(min(len(words) - 4, 512))), dtype=np.uint64)
    return (h[:, None] * MUL[None, :] + ADD[None, :]).min(0)


def tier(row, task):
    """3: answer or tests carry evidence. 2: static or partial evidence. 1: none."""
    v = row.get('verification') or {}
    level = str(v.get('level', ''))
    if task == 'math':
        return 3 if v.get('status') == 'SOURCE_REFERENCE_ANSWER_MATCHED' else 1
    if task == 'coder':
        if level.startswith('UPSTREAM_TESTED') and (v.get('upstream_reported_pass_rate') or 0) >= 1 and (v.get('distinct_test_count') or 0) >= 5:
            return 3
        return 2 if row.get('tests') else 1
    return 2 if row.get('evidence') or row.get('source', '').startswith('stanford') else 1


def check(row, task):
    prompt, response = row.get('prompt') or '', row.get('response') or row.get('answer') or ''
    if not prompt.strip() or not response.strip():
        return 'empty'
    n = (row.get('token_counts') or {}).get('response') or len(response) // 3
    if n > MAX_RESPONSE[task]:
        return 'too_long'
    if response.count('```') % 2:
        return 'unbalanced_fence'
    if IDENTITY.search(response):
        return 'teacher_identity'
    if REFUSAL.search(response):
        return 'refusal'
    if repetitive(response):
        return 'repetitive'
    if response.rstrip()[-1] in ',;:(' :
        return 'truncated_tail'
    if task == 'math':
        if '<think>' in response and '</think>' not in response:
            return 'open_think'
        tail = response.split('</think>')[-1]
        if not tail.strip():
            return 'no_final_answer'
    if task == 'coder' and row.get('code'):
        try:
            ast.parse(row['code'])
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return 'code_syntax'
    if task == 'chat' and n < 8 and not row.get('evidence'):
        return 'too_short'
    return None


class W:
    table = None


def init(table):
    W.table = np.load(table, mmap_mode='r')


def hit(text):
    g = ngrams(text)
    if not len(g):
        return False
    at = np.searchsorted(W.table, g)
    at[at == len(W.table)] = 0
    return bool((W.table[at] == g).any())


def scan(job):
    path, out = job
    stem = os.path.basename(path).replace('.candidates.jsonl', '')
    stats = collections.Counter()
    streams = {}
    sigs = {t: [] for t in ('chat', 'coder', 'math')}
    for line in open(path):
        row = json.loads(line)
        task = TASK.get(row.get('domain'))
        if task is None:
            stats['unknown_domain'] += 1
            continue
        stats['in:' + task] += 1
        reason = check(row, task)
        if reason is None and (hit(row['prompt']) or hit(row.get('response') or row.get('answer') or '')):
            reason = 'eval_13gram'
        if reason:
            stats[reason + ':' + task] += 1
            continue
        keep = dict(uid=row['record_uid'], task=task, source=row.get('source'), tier=tier(row, task), prompt=row['prompt'],
                    response=row.get('response') or row.get('answer'), final_answer=row.get('final_answer'), tests=row.get('tests'),
                    code=row.get('code'), entry_point=row.get('entry_point'), ntok=(row.get('token_counts') or {}).get('total'))
        if task not in streams:
            streams[task] = open(f'{out}/s1/{task}-{stem}.jsonl', 'w')
        streams[task].write(json.dumps(keep, ensure_ascii=False) + '\n')
        sigs[task].append(minhash(row['prompt']))
        stats['kept:' + task] += 1
    for task, stream in streams.items():
        stream.close()
        np.save(f'{out}/s1/{task}-{stem}.sig.npy', np.stack(sigs[task]))
    return stats


def dedup(out, task):
    """Band-bucket union-find. Within a cluster the highest tier, then the longest response, survives."""
    files = sorted(glob.glob(f'{out}/s1/{task}-*.jsonl'))
    sig = np.concatenate([np.load(f[:-6] + '.sig.npy') for f in files])
    n = len(sig)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in range(BANDS):
        key = np.ascontiguousarray(sig[:, b * ROWS:(b + 1) * ROWS]).view(np.dtype((np.void, ROWS * 8))).ravel()
        order = np.argsort(key, kind='stable')
        same = np.flatnonzero(key[order][1:] == key[order][:-1])
        for i in same:
            a, c = find(order[i]), find(order[i + 1])
            if a != c:
                parent[c] = a
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    # Math sources hold several solutions per problem: distinct solutions teach, so keep the most concise few.
    limit = KEEP_PER_CLUSTER.get(task, 1)
    best = {}
    i = rows = 0
    for f in files:
        for line in open(f):
            r = json.loads(line)
            score = (r['tier'], -len(r['response'])) if task == 'math' else (r['tier'], min(len(r['response']), 6000))
            bucket = best.setdefault(int(roots[i]), [])
            bucket.append((score, i, line))
            bucket.sort(key=lambda x: x[:2], reverse=True)
            del bucket[limit:]
            i += 1
    with open(f'{out}/{task}.jsonl.part', 'w') as sink:
        for bucket in best.values():
            for _, _, line in bucket:
                sink.write(line); rows += 1
    os.replace(f'{out}/{task}.jsonl.part', f'{out}/{task}.jsonl')
    print('DEDUP', task, n, '->', rows, flush=True)
    return n, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--table', required=True); ap.add_argument('--workers', type=int, default=64)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/s1', exist_ok=True)
    table = f'{a.out}/eval_ngrams.npy'
    extra = [ngrams(json.dumps(json.loads(l), ensure_ascii=False)) for l in open(HOLDOUT)] if os.path.exists(HOLDOUT) else []
    np.save(table, np.unique(np.concatenate([np.load(a.table)] + extra)))
    jobs = [(p, a.out) for p in sorted(glob.glob(f'{SHARDS}/*.candidates.jsonl'))]
    total = collections.Counter()
    with mp.Pool(a.workers, initializer=init, initargs=(table,)) as pool:
        for s in pool.imap_unordered(scan, jobs):
            total.update(s)
    report = dict(filter=dict(sorted(total.items())), dedup={t: dedup(a.out, t) for t in ('chat', 'coder', 'math') if glob.glob(f'{a.out}/s1/{t}-*.jsonl')})
    json.dump(report, open(f'{a.out}/SELECT_REPORT.json', 'w'), indent=1)
    print('SELECT_DONE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
