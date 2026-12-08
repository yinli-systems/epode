#!/usr/bin/env python3
"""Tokenize text sources into domain reels on LOCAL disk. CPU only; inputs are read-only.

Why not the v11 builder: it kept its SQLite index and read-back files on /workspace, an object-store FUSE mount,
and died twice with corruption and short reads. Here each input file is one independent job that writes a local
temporary file and renames it, so a crash loses one file and a rerun skips everything finished.

Per document: drop upstream review flags, drop any 13-gram hit against the evaluation sets, drop exact duplicates
(the kf1b_mix_v4 pass checks against the hashes of the candidate pass), tokenize, append.
Not done here: semantic checks and near-duplicate removal.

pretrain_next changes (see ../patches/build_reels_next.diff):
  * control strings: a literal "<|eot|>", "<|user|>", "<|reserved_0|>" ... inside web/code text is matched by the
    tokenizer as the special token even with add_special_tokens=False (checked: "<|eot|>" -> id 0, which also cuts the
    document in the attention mask). They are removed before encoding (stats 'control_strings').
  * every part file now ENDS with EOT as well, so the last document of each part is closed (was: led by EOT only).
  * repetition filter (quality_next.repetition_reject, Gopher rules + a Chinese 10-char rule) on non-code domains.
  * --drop-hashes: sorted uint64 .npy of doc_hash values to drop (near-duplicates from neardup_minhash.py).
"""
import argparse
import fnmatch
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['RAYON_NUM_THREADS'] = '1'
import numpy as np
import pyarrow.parquet as pq

C = '/workspace/keyframe_data_quality/quality_v9_50b_20261106/candidates'
SOURCES = {
    'edu': [f'{C}/fineweb_edu_100bt/*.parquet'],
    'wiki_en': [f'{C}/wikipedia_en/*.parquet'],
    'wiki_zh': [f'{C}/wikipedia_zh/*.parquet'],
    'code': [f'{C}/python_l2/*.parquet'],
    'code_doc': [f'{C}/opencoder_documentation/*.parquet'],
    'math': [f'{C}/finemath4/*.parquet'],
    'math_web': [f'{C}/infiwebmath4/*.parquet'],
}
EVAL_FILES = ['/opt/omni-tide-20261102/data/keyframe_evalset_v4.json', '/opt/omni-tide-20261102/data/keyframe_genevalset_v2.json',
              '/opt/omni-tide-20261102/data/codeset.json']
# Upstream records no per-file origin for this code corpus. These flags concern rights tracking, not text quality; every
# quality flag (syntax, credentials, email, repetition) still drops the row. Release must revisit this.
PROVENANCE_ONLY_FLAGS = {'code_origin_license_not_recorded', 'missing_document_origin'}
N = 13
WORD = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)
POWERS = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(N)], dtype=np.uint64)
EOT = 0


def word_ids(text):
    words = WORD.findall(text.lower())
    if len(words) < N:
        return None
    return np.fromiter((hash_word(w) for w in words), dtype=np.uint64, count=len(words))


_CACHE = {}


def hash_word(word):
    value = _CACHE.get(word)
    if value is None:
        value = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), 'little')
        if len(_CACHE) < 4_000_000:
            _CACHE[word] = value
    return value


def ngrams(text):
    ids = word_ids(text)
    if ids is None:
        return np.empty(0, dtype=np.uint64)
    out = np.zeros(len(ids) - N + 1, dtype=np.uint64)
    for j in range(N):
        out += ids[j:j + len(out)] * POWERS[j]     # wraps modulo 2^64 by design
    return out


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def build_eval_index(path):
    grams = [ngrams(s) for f in EVAL_FILES for s in strings(json.load(open(f))) if len(s) >= 40]
    table = np.unique(np.concatenate(grams))
    np.save(path, table)
    print('EVAL_NGRAMS', len(table), flush=True)


class Job:
    table = tok = seen = spool = drop = None
    controls = ()


NO_REPETITION_FILTER = ('code', 'swe', 'stack', 'crane_code', 'opc')   # duplicated lines are normal in source code


def setup(tokenizer, table, seen, spool, drop=''):
    Job.spool = spool
    from tokenizers import Tokenizer
    Job.tok = Tokenizer.from_file(tokenizer)
    Job.controls = tuple(sorted((t.content for t in Job.tok.get_added_tokens_decoder().values()), key=len, reverse=True))
    Job.table = np.load(table, mmap_mode='r')
    Job.seen = np.load(seen, mmap_mode='r') if seen else None
    Job.drop = np.load(drop, mmap_mode='r') if drop else None


def strip_controls(text, stats):
    if '<|' not in text:
        return text
    for c in Job.controls:
        if c in text:
            stats['control_strings'] = stats.get('control_strings', 0) + text.count(c)
            text = text.replace(c, '')
    return text


def contaminated(text):
    g = ngrams(text)
    if not len(g):
        return False
    at = np.searchsorted(Job.table, g)
    at[at == len(Job.table)] = 0
    return bool((Job.table[at] == g).any())


def doc_hash(text):
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8', 'replace'), digest_size=8).digest(), 'little')


def flush(texts, stream, hashes, stats):
    if not texts:
        return
    for text, enc in zip(texts, Job.tok.encode_batch_fast(texts, add_special_tokens=False)):
        ids = np.asarray(enc.ids, dtype=np.uint32)
        if ids.max(initial=0) > 65535:
            raise ValueError('Token id exceeds uint16')
        np.concatenate(([EOT], ids)).astype(np.uint16).tofile(stream)
        stats['tokens'] += len(ids) + 1
        stats['bytes'] += len(text.encode('utf-8', 'replace'))
        stats['docs'] += 1
        hashes.append(doc_hash(text))
    texts.clear()


def in_sorted(table, h):
    at = int(np.searchsorted(table, np.uint64(h)))
    return at < len(table) and int(table[at]) == h


def accept(text, stats, seen_local, domain=''):
    if not text or not text.strip():
        stats['empty'] += 1
        return False
    if not domain.startswith(NO_REPETITION_FILTER) and 'code' not in domain:
        import quality_next
        why = quality_next.repetition_reject(text, 'math' if 'math' in domain else 'prose')
        if why:
            stats['repetition'] = stats.get('repetition', 0) + 1
            return False
    if contaminated(text):
        stats['eval_13gram'] += 1
        return False
    h = doc_hash(text)
    if h in seen_local:
        stats['duplicate_local'] += 1
        return False
    if Job.seen is not None:
        at = int(np.searchsorted(Job.seen, np.uint64(h)))
        if at < len(Job.seen) and int(Job.seen[at]) == h:
            stats['duplicate_global'] += 1
            return False
    if Job.drop is not None and in_sorted(Job.drop, h):
        stats['near_duplicate'] = stats.get('near_duplicate', 0) + 1
        return False
    seen_local.add(h)
    return True


def rows_parquet(path, stats):
    # /workspace serves whole-file reads at ~190 MB/s but Parquet's random reads at ~0.2 MB/s: always spool first.
    if not path.startswith('/workspace'):
        yield from read_parquet(path, stats)
        return
    spool = f'{Job.spool}/{os.getpid()}.parquet'
    shutil.copyfile(path, spool)
    try:
        yield from read_parquet(spool, stats)
    finally:
        os.remove(spool)


def read_parquet(path, stats):
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    columns = ['text'] + [c for c in ('review_flags', 'split') if c in names]
    for batch in pf.iter_batches(batch_size=512, columns=columns, use_threads=False):
        rows = batch.to_pylist()
        for r in rows:
            if set(r.get('review_flags') or ()) - PROVENANCE_ONLY_FLAGS:
                stats['review_flag'] += 1
                continue
            if r.get('split') not in (None, 'train'):     # validation rows stay out of training
                stats['heldout_split'] = stats.get('heldout_split', 0) + 1
                continue
            yield r['text']


def rows_jsonl(path, stats):
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            yield row.get('text') or row.get('content') or ''


GATE_DOMAIN = {'swallow_code': 'python_code', 'opc_anneal': 'python_code', 'hq_code': 'python_code', 'swallow_math_qa': 'mathematics',
               'swallow_math_text': 'mathematics', 'hq_math': 'mathematics', 'finepdfs_edu': 'educational_knowledge', 'edu_zh': 'chinese_knowledge',
               'hq_instruct': 'general_knowledge'}


def gated(rows, domain, stats):
    """New sources skipped the 50B intake, so they get its objective rejects here (secrets, control bytes, spam...)."""
    import kf50b_quality as quality
    target = GATE_DOMAIN[domain]
    for text in rows:
        if text and quality.assess_text(text, target, {})['reject']:
            stats['quality_reject'] += 1
            continue
        yield text


def rows_legacy(path, stats):
    """kf1b_mix_v4 reel: cl100k uint32 with EOT 100257. The first and last fragments may be cut, so both are dropped."""
    import tiktoken
    enc = tiktoken.get_encoding('cl100k_base')
    ids = np.memmap(path, dtype=np.uint32, mode='r')
    ends = np.flatnonzero(ids == 100257)
    for a, b in zip(ends[:-1], ends[1:]):
        doc = ids[a + 1:b]
        if len(doc):
            yield enc.decode(doc.tolist())


def is_chinese(text):
    sample = text[:2000]
    return sum('一' <= ch <= '鿿' for ch in sample) > .3 * max(1, len(sample))


def process(job):
    domain, path, out_root, kind = job
    stem = hashlib.sha1(path.encode()).hexdigest()[:16]
    report = f'{out_root}/_reports/{domain}-{stem}.json'
    if os.path.exists(report):
        return 'skip'
    start = time.time()
    stats = dict(domain=domain, path=path, tokens=0, bytes=0, docs=0, empty=0, review_flag=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, quality_reject=0)
    names = {domain: None} if kind != 'legacy' else {domain + '_en': None, domain + '_zh': None}
    temporary = {}
    for name in names:
        os.makedirs(f'{out_root}/{name}', exist_ok=True)
        temporary[name] = f'{out_root}/{name}/.{stem}.partial'
        names[name] = open(temporary[name], 'wb')
    reader = {'parquet': rows_parquet, 'jsonl': rows_jsonl, 'legacy': rows_legacy}[kind]
    seen_local, hashes = set(), []
    pending = {name: [] for name in names}
    rows = reader(path, stats)
    if domain in GATE_DOMAIN:
        rows = gated(rows, domain, stats)
    for text in rows:
        text = strip_controls(text, stats) if text else text
        if not accept(text, stats, seen_local, domain):
            continue
        name = domain if kind != 'legacy' else (domain + ('_zh' if is_chinese(text) else '_en'))
        pending[name].append(text)
        if len(pending[name]) >= 256:
            flush(pending[name], names[name], hashes, stats)
    for name, stream in names.items():
        flush(pending[name], stream, hashes, stats)
        np.asarray([EOT], dtype=np.uint16).tofile(stream)      # close the last document of the part
        stats['tokens'] += 1
        stream.close()
        os.replace(temporary[name], f'{out_root}/{name}/{stem}.u16')
    np.save(f'{out_root}/_hashes/{domain}-{stem}.npy', np.asarray(hashes, dtype=np.uint64))
    stats['seconds'] = round(time.time() - start, 1)
    with open(report + '.tmp', 'w') as stream:
        json.dump(stats, stream)
    os.replace(report + '.tmp', report)
    print('DONE', domain, os.path.basename(path), stats['tokens'], stats['eval_13gram'], stats['seconds'], flush=True)
    return 'done'


def merge_hashes(out_root, target):
    parts = [np.load(f) for f in glob.glob(f'{out_root}/_hashes/*.npy')]
    table = np.unique(np.concatenate(parts))
    np.save(target, table)
    print('HASHES', len(table), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--workers', type=int, default=96)
    ap.add_argument('--domains', default=','.join(SOURCES))
    ap.add_argument('--extra', default='', help='domain=glob,...  parquet or jsonl with a text field')
    ap.add_argument('--skip-reports', default='', help='report directory from another machine; files named there are not repeated')
    ap.add_argument('--limit', default='', help='domain=N caps candidate files per domain, counting those already done')
    ap.add_argument('--legacy-name', default='legacy')
    ap.add_argument('--legacy', default='', help='glob of kf1b_mix_v4 reels; requires a completed candidate pass')
    ap.add_argument('--drop-hashes', default='', help='sorted uint64 .npy of doc hashes to drop (neardup_minhash.py output)')
    a = ap.parse_args()
    if a.out.startswith('/workspace'):
        raise SystemExit('Build on local disk; /workspace is object storage. Copy the finished reels afterwards.')
    os.makedirs(f'{a.out}/_reports', exist_ok=True); os.makedirs(f'{a.out}/_hashes', exist_ok=True); os.makedirs(f'{a.out}/_spool', exist_ok=True)
    table = f'{a.out}/_eval_ngrams.npy'
    if not os.path.exists(table):
        build_eval_index(table)
    seen = ''
    jobs = []
    if a.legacy:
        seen = f'{a.out}/_seen.npy'
        merge_hashes(a.out, seen)
        jobs = [(a.legacy_name, p, a.out, 'legacy') for p in sorted(glob.glob(a.legacy))]
    else:
        for domain in filter(None, a.domains.split(',')):
            jobs += [(domain, p, a.out, 'parquet') for pat in SOURCES[domain] for p in sorted(glob.glob(pat))]
        for item in filter(None, a.extra.split(',')):
            domain, pat = item.split('=', 1)
            jobs += [(domain, p, a.out, 'jsonl' if p.endswith('.jsonl') else 'parquet') for p in sorted(glob.glob(pat, recursive=True))]
    done_elsewhere = {json.load(open(f))['path'] for f in glob.glob(a.skip_reports + '/*.json')} if a.skip_reports else set()
    limits = {k: int(v) for k, v in (x.split('=') for x in a.limit.split(','))} if a.limit else {}
    counts = {}
    for path in done_elsewhere:
        for domain, patterns in SOURCES.items():
            if any(fnmatch.fnmatch(path, p) for p in patterns):
                counts[domain] = counts.get(domain, 0) + 1
    kept = []
    for job in jobs:
        if job[1] in done_elsewhere:
            continue
        if job[0] in limits:
            if counts.get(job[0], 0) >= limits[job[0]]:
                continue
            counts[job[0]] = counts.get(job[0], 0) + 1
        kept.append(job)
    jobs = kept
    print('JOBS', len(jobs), flush=True)
    with mp.Pool(a.workers, initializer=setup, initargs=(a.tokenizer, table, seen, f'{a.out}/_spool', a.drop_hashes)) as pool:
        done = list(pool.imap_unordered(process, jobs))
    totals = {}
    for f in glob.glob(f'{a.out}/_reports/*.json'):
        r = json.load(open(f)); t = totals.setdefault(r['domain'], {})
        for k, v in r.items():
            if isinstance(v, (int, float)) and k != 'seconds':
                t[k] = t.get(k, 0) + v
    json.dump(totals, open(f'{a.out}/SUMMARY.json', 'w'), indent=1)
    print('COMPLETE', done.count('done'), 'new', done.count('skip'), 'skipped', json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
