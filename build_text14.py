#!/usr/bin/env python3
"""Turn the v14 downloads (jsonl.zst and parquet) into uint16 reels.

Per document, in order: length, a source-specific format check, rule-based quality filters for crawled text,
13-gram eval decontamination and exact dedup (both from build_reels_v12). Every rejection is counted by reason.

usage: build_text14.py --raw R --out O --table T --tokenizer J [--workers 24] [--only a,b] [--limit-files N]
"""
import argparse, glob, io, json, os, re, shutil, time
from multiprocessing import Pool
import pyarrow as pa
import pyarrow.parquet as pq
import build_reels_v12 as B

DOL = 'allenai__dolma3_dolmino_mix-100B-1125/data/ingredient1-'
MCQ = re.compile(r'^Question:.+\nA\. .+\nB\. .+\nC\. .+\nD\. .+\n\nAnswer: [ABCD]\s*$', re.S)
MCQ_PARTS = re.compile(r'^Question:\s*(.+?)\nA\. (.+?)\nB\. (.+?)\nC\. (.+?)\nD\. (.+?)\n\nAnswer: ([ABCD])\s*$', re.S)


def to_mmlu(text, cloze):
    """Flashcard -> the exact MMLU letter or cloze template eval_kf12 scores (header without a subject)."""
    m = MCQ_PARTS.match(text)
    if not m:
        return None
    q, opts, gold = m.group(1).strip(), [m.group(i).strip() for i in range(2, 6)], 'ABCD'.index(m.group(6))
    if len(set(opts)) < 4:
        return None
    if cloze:
        return f'The following are questions.\n\nQuestion: {q}\nAnswer: {opts[gold]}'
    return 'The following are multiple choice questions (with answers).\n\n' + q + '\n' + '\n'.join(f'{"ABCD"[i]}. {o}' for i, o in enumerate(opts)) + f'\nAnswer: {"ABCD"[gold]}'


TRANSFORM = dict(fc_mmlu=lambda s: to_mmlu(s, False), fc_mmlu_cf=lambda s: to_mmlu(s, True))
# Conservative: only terms that almost never occur in educational text. Matched on lowercase word boundaries.
ADULT = re.compile(r'\b(porn\w*|xxx|nsfw|blowjob|orgasm\w*|hentai|camgirl\w*|escort service|nude pics|onlyfans|milf)\b')
SPAM = re.compile(r'\b(click here|buy now|free shipping|casino|viagra|cialis|payday loan)\b')

# domain: (glob under raw, check, min characters, crawled)
SPEC = dict(
    mcq_flashcards=(DOL + 'reddit_to_flashcards/**/*.zst', 'mcq', 80, False),
    fc_mmlu=(DOL + 'reddit_to_flashcards/**/*.zst', 'mcq', 80, False),
    fc_mmlu_cf=(DOL + 'reddit_to_flashcards/**/*.zst', 'mcq', 80, False),
    synth_qa=(DOL + 'nemotron-synth-qa/**/*.zst', None, 400, True),
    wiki_rcqa=(DOL + 'wiki_to_rcqa-part*/**/*.zst', None, 300, False),
    flan=(DOL + 'dolmino_1-flan/**/*.zst', None, 200, False),
    tulu_sft=(DOL + 'tulu-3-sft/**/*.zst', None, 100, False),
    gen_reason=(DOL + 'general_reasoning_mix/**/*.zst', None, 200, False),
    sci_pdf=(DOL + 'olmocr_science_pdfs-high_quality-*/**/*.zst', None, 1500, True),
    cc_top=(DOL + 'common_crawl-high-quality_*/**/*.zst', None, 600, True),
    stem_crawl=(DOL + 'stem-heavy-crawl/**/*.zst', None, 600, True),
    crane_math=(DOL + 'cranemath/**/*.zst', None, 200, False),
    mega_math=(DOL + 'megamatt/**/*.zst', None, 200, False),
    tiny_math=(DOL + 'tinymath-*/**/*.zst', None, 100, False),
    math_reason=(DOL + '*-reasoning/**/*.zst', None, 300, False),
    omr_reason=(DOL + 'omr-rewrite-fullthoughts/**/*.zst', None, 300, False),
    crane_code=(DOL + 'cranecode/**/*.zst', None, 200, False),
    stack_edu_top=(DOL + 'stack_edu-fim_vigintile_19_*/**/*.zst', None, 200, False),
    zh_edu=('opencsg__Fineweb-Edu-Chinese-V2.1/[34]_[45]/**/*.parquet', 'zh', 300, True),
)


def rows(path):
    if path.endswith('.parquet'):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=['text']):
            for t in batch.column(0).to_pylist():
                yield t
        return
    for line in io.TextIOWrapper(pa.CompressedInputStream(pa.OSFile(path), 'zstd'), encoding='utf-8'):
        yield json.loads(line).get('text')


def bad_crawl(text, stats):
    low = text.lower()
    if ADULT.search(low):
        stats['adult'] += 1; return True
    if len(SPAM.findall(low)) >= 2:
        stats['spam'] += 1; return True
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) >= 8 and len(set(lines)) / len(lines) < .7:
        stats['repeated_lines'] += 1; return True
    if lines and sum(len(l) < 30 for l in lines) / len(lines) > .6 and len(lines) >= 10:
        stats['list_like'] += 1; return True
    return False


def run(job):
    domain, path, out, spool = job
    _, check, min_chars, crawled = SPEC[domain]
    rel = os.path.relpath(path, os.path.dirname(os.path.dirname(path))).replace('/', '_')
    target = f'{out}/{domain}/{rel.rsplit(".", 1)[0]}.u16'
    if os.path.exists(target):
        return domain, 0, 0
    stats = dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0, short=0,
                 format=0, not_chinese=0, adult=0, spam=0, repeated_lines=0, list_like=0)
    local = path
    if path.startswith('/workspace'):            # whole-file copy first; object storage is slow at small reads
        local = f'{spool}/{os.getpid()}_{os.path.basename(path)}'; shutil.copyfile(path, local)
    seen, texts, hashes, t0 = set(), [], [], time.time()
    try:
        with open(target + '.tmp', 'wb') as stream:
            for text in rows(local):
                if not text or len(text) < min_chars:
                    stats['short'] += 1; continue
                if check == 'mcq' and not MCQ.match(text):
                    stats['format'] += 1; continue
                if check == 'zh' and not B.is_chinese(text):
                    stats['not_chinese'] += 1; continue
                if crawled and bad_crawl(text, stats):
                    continue
                if B.accept(text, stats, seen):          # decontaminate the plain item, before any template header is added
                    if domain in TRANSFORM:
                        text = TRANSFORM[domain](text)
                        if text is None:
                            stats['format'] += 1; continue
                    texts.append(text)
                if len(texts) >= 256:
                    B.flush(texts, stream, hashes, stats)
            B.flush(texts, stream, hashes, stats)
    finally:
        if local != path:
            os.remove(local)
    os.replace(target + '.tmp', target)
    print('DONE', domain, rel, json.dumps(stats), round(time.time() - t0), flush=True)
    return domain, stats['tokens'], stats['docs']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('raw', 'out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--spool', default='/opt/data14/spool')
    ap.add_argument('--workers', type=int, default=24); ap.add_argument('--only', default=''); ap.add_argument('--limit-files', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.spool, exist_ok=True)
    jobs = []
    for d, spec in SPEC.items():
        if a.only and d not in a.only.split(','):
            continue
        fs = sorted(glob.glob(f'{a.raw}/{spec[0]}', recursive=True))
        fs = fs[:a.limit_files] if a.limit_files else fs
        if fs:
            os.makedirs(f'{a.out}/{d}', exist_ok=True)
        jobs += [(d, f, a.out, a.spool) for f in fs]
    print('JOBS', len(jobs), flush=True)
    total = {}
    with Pool(a.workers, initializer=B.setup, initargs=(a.tokenizer, a.table, '', a.spool)) as pool:
        for d, tok, docs in pool.imap_unordered(run, jobs):
            total[d] = total.get(d, 0) + tok
    print('BUILD_DONE', json.dumps(total), flush=True)
