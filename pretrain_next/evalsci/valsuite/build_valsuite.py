#!/usr/bin/env python3
"""Build the validation suite (evalsci/valsuite) from text that is on disk now. CPU only; every input is read-only.

Output (--out):
  lm/<slice>.<bucket>.jsonl     pure LM slices, one document window per line: {id, text, slice, lang, domain, bucket, src, contam}
                                buckets by UTF-8 bytes (tokenizer-independent): b1k <= 4,000 B (~1k tokens), b4k = 16,000 B
                                (~4k tokens), b16k = 64,000 B (~16k tokens; books and papers only, also used for loss-vs-position)
  probes/<probe>.jsonl          capability probes (vs_probes.py): maths (steps / answer / contrastive / MC), code (held-out
                                functions, contrastive buggy bodies with tests, `pass`-stub), cloze + fact pairs, stop (EOT, chat END)
                                and repetition propensity
  valsuite_13gram.npy           sorted uint64 word-13-gram hashes of every suite text, same hash as code/build_reels_next.py:
                                np.unique(concat(eval_table, this)) makes the flagship builder drop any training document that
                                shares a 13-gram with the suite => the suite is unseen by the flagship BY CONSTRUCTION
  valsuite_doc_hashes.npy       blake2b-64 of every LM window (exact-duplicate exclusion)
  manifest.json                 counts, bytes, sha256 per file, contamination status per source and model lineage, decon stats

Decontamination against benchmark test sets: every item with >= 1 word-13-gram shared with any line (>= 20 chars) of the
benchmark test files (--bench-glob; default the /opt/evals17 decon sets: 60+ benchmarks incl. MMLU(-Pro), GPQA, GSM8K, MATH,
HumanEval(+), MBPP(+), LiveCodeBench, BigCodeBench, CMMLU, C-Eval, MMMLU, INCLUDE, AIME/HMMT, HLE, SimpleQA) is dropped.

usage (new pod, CPU cores 64-255):
  taskset -c 64-255 /opt/vllm-venv/bin/python build_valsuite.py --out /opt/pretrain_next/evalsci/valsuite/suite_v1
"""
import argparse, glob, gzip, json, os, random, sys, time, warnings
warnings.filterwarnings('ignore', category=SyntaxWarning)   # ast.parse of held-out code files
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vs_common as C
import vs_probes as P

HELD = '/opt/keyframe-v12-20261106/tok/heldout'
SD2 = '/workspace/saga_data_v2_20261125/raw'
# decon_scan18.py (2026-11-11) on the first 150 held-out docs per domain vs the 65K reels (val_clean18.py docstring)
SCAN18 = {'code_doc': 133, 'math': 140, 'math_web': 128, 'wiki_en': 101, 'edu_en': 34, 'code_py': 24, 'wiki_zh': 0}


def held_contam(dom):
    return {'v12_saga7b_lineage': f'partly seen: {SCAN18[dom]}/150 of the first 150 held-out docs were found in the 65K reels '
                                  f'(decon_scan18, 2026-11-11); the reels are deleted, so per-doc status beyond that is unknown',
            'note_verse_canto': 'unknown (different data pipelines; same public sources)',
            'flagship': 'unseen by construction once valsuite_13gram.npy is merged into the builder table'}


SOURCES = [
    # slice, path, format, lang, domain, {bucket: n docs for LM}, probe pool size, contamination
    ('wiki_en', f'{HELD}/wiki_en.jsonl', 'jsonstr', 'en', 'encyclopedic', {'b1k': 350, 'b4k': 120}, 600, held_contam('wiki_en')),
    ('wiki_zh', f'{HELD}/wiki_zh.jsonl', 'jsonstr', 'zh', 'encyclopedic', {'b1k': 500, 'b4k': 150}, 2000, held_contam('wiki_zh')),
    ('edu_en', f'{HELD}/edu_en.jsonl', 'jsonstr', 'en', 'web_edu', {'b1k': 500, 'b4k': 150}, 1200, held_contam('edu_en')),
    ('math_en', f'{HELD}/math.jsonl', 'jsonstr', 'en', 'math', {'b1k': 350, 'b4k': 120}, 400, held_contam('math')),
    ('mathweb_en', f'{HELD}/math_web.jsonl', 'jsonstr', 'en', 'math_web', {'b1k': 200, 'b4k': 60}, 60, held_contam('math_web')),
    ('code_py', f'{HELD}/code_py.jsonl', 'jsonstr', 'python', 'code', {'b1k': 350, 'b4k': 120}, 650, held_contam('code_py')),
    ('code_doc', f'{HELD}/code_doc.jsonl', 'jsonstr', 'en', 'code_doc', {'b1k': 300, 'b4k': 80}, 300, held_contam('code_doc')),
    ('books_en', f'{SD2}/doab/doab-0000.json.gz', 'jsonl_gz', 'en', 'books', {'b1k': 200, 'b4k': 150, 'b16k': 150}, 150,
     {'v12_saga7b_lineage': 'DOAB (common-pile doab_filtered, downloaded 2026-11-25, DATA_READY training_started=false) is in no recorded '
                            'Epode/Saga mix (mixes have pg19_28 / textbook19 only); web copies of some books are possible',
      'note_verse_canto': 'not in any recorded mix; web copies possible', 'flagship': 'unseen by construction (blocklist)'}),
    ('edubooks_en', f'{SD2}/pressbooks/pressbooks-0000.json.gz', 'jsonl_gz', 'en', 'edu_books', {'b1k': 250, 'b4k': 120}, 200,
     {'v12_saga7b_lineage': 'Pressbooks OER pages are on the open web: some may be inside fineweb-edu (possible, not measured)',
      'note_verse_canto': 'possible via web crawl', 'flagship': 'unseen by construction (blocklist)'}),
    ('science_en', f'{SD2}/libretexts/libretexts-0000.json.gz', 'jsonl_gz', 'en', 'science_edu', {'b1k': 250, 'b4k': 120}, 200,
     {'v12_saga7b_lineage': 'LibreTexts pages are on the open web: some may be inside fineweb-edu (possible, not measured)',
      'note_verse_canto': 'possible via web crawl', 'flagship': 'unseen by construction (blocklist)'}),
    ('papers_en', f'{SD2}/dolmino_pes2o/data/pes2o/pes2o-0000.json.gz', 'jsonl_gz', 'en', 'science_papers', {'b1k': 300}, 100,
     {'v12_saga7b_lineage': 'LIKELY SEEN: pes2o16_v7 is in mix7b65_v12 and mid41 (same papers, other release); use for deltas only',
      'note_verse_canto': 'likely seen (pes2o is a standard source)', 'flagship': 'unseen by construction (blocklist)'}),
]
# Slices the flagship needs that have no unseen text on any pod today:
MISSING = {
    'web_ar / wiki_ar / books_ar': 'no Arabic text on any pod (2026-11-29). Builder accepts any jsonl/json.gz/parquet source: add a '
                                   'post-cutoff Arabic Wikipedia / news dump, then register it in SOURCES',
    'web_zh / books_zh / news_zh': 'only wiki_zh is available',
    'web_en (generic, non-edu)': 'only fineweb-edu style edu_en is available (DCLM raw is not on the pods)',
    'code by language (c/cpp/java/js/ts/go/rust/sql/shell)': 'only Python + code documentation; stack-edu raw is deleted',
    'post-cutoff (time-split) text': 'the strongest guarantee for OLD checkpoints; needs a fresh download (approval)',
}
BUCKET_BYTES = {'b1k': 4000, 'b4k': 16000, 'b16k': 64000}


def stream(path, fmt, limit):
    if fmt == 'jsonstr':
        with open(path) as f:
            for i, l in enumerate(f):
                if i >= limit:
                    return
                v = json.loads(l)
                yield v if isinstance(v, str) else (v.get('text') or v.get('t') or '')
    else:
        with gzip.open(path, 'rt', errors='replace') as f:
            for i, l in enumerate(f):
                if i >= limit:
                    return
                try:
                    yield json.loads(l).get('text') or ''
                except Exception:
                    continue


def window(text, nbytes, start_frac):
    """A window of nbytes starting at start_frac of the text, aligned to the next paragraph start."""
    b = text.encode('utf-8')
    if len(b) <= nbytes or start_frac <= 0:
        return C.cut_bytes(text, nbytes)
    s = int(len(b) * start_frac)
    if s + nbytes > len(b):
        s = max(0, len(b) - nbytes)
    t = b[s:].decode('utf-8', 'ignore')
    k = t.find('\n\n')
    if 0 <= k < 4000:
        t = t[k + 2:]
    return C.cut_bytes(t, nbytes)


def ok_text(t, lang, domain):
    if not t or len(t) < 200:
        return False
    if lang == 'zh' or 'code' in domain or 'python' == lang:
        return True
    letters = sum(ch.isalpha() for ch in t[:20000]); return letters / max(1, len(t[:20000])) > 0.55


def bench_table(globs):
    t0 = time.time(); files = sorted({f for g in globs for f in glob.glob(g)})
    grams, nl = [], 0
    for f in files:
        for l in open(f, errors='ignore').read().splitlines():
            if len(l) >= 20:
                g = C.ngrams(l)
                if len(g):
                    grams.append(g); nl += 1
    tab = np.unique(np.concatenate(grams)) if grams else np.empty(0, np.uint64)
    print(f'BENCH_TABLE files={len(files)} lines={nl} ngrams={len(tab)} {time.time() - t0:.0f}s', flush=True)
    return tab, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=20261129)
    ap.add_argument('--bench-glob', nargs='+', default=['/opt/evals17/decon/*.txt', '/opt/evals17/decon18/*.txt', '/opt/evals17/decon18_hle/*.txt',
                                                        '/opt/evals17/decon_extra23/*.txt', '/opt/evals17/decontam17.txt'])
    ap.add_argument('--scale', type=float, default=1.0, help='multiply every count (0.05 = quick test)')
    ap.add_argument('--n-math', type=int, default=3000); ap.add_argument('--n-codepair', type=int, default=800)
    a = ap.parse_args(); rng = random.Random(a.seed); os.makedirs(a.out, exist_ok=True)
    sc = lambda n: max(2, int(n * a.scale))
    tab, bench_files = bench_table(a.bench_glob)
    man = dict(built=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), seed=a.seed, bench_files=len(bench_files),
               bench_ngrams=int(len(tab)), slices={}, probes={}, missing_slices=MISSING, files={})
    all_text, doc_hashes, pools = [], [], {}
    seen_hash = set()
    for sl, path, fmt, lang, dom, buckets, n_probe, contam in SOURCES:
        if not os.path.exists(path):
            man['slices'][sl] = dict(error='missing ' + path); print('MISSING', sl, path, flush=True); continue
        need = {b: sc(n) for b, n in buckets.items()}; n_probe = sc(n_probe)
        st = dict(read=0, short_or_junk=0, bench_13gram=0, dup=0, kept={b: 0 for b in need}, probe_pool=0, bytes={b: 0 for b in need})
        rows = {b: [] for b in need}; pool = []
        limit = 10 ** 7 if fmt == 'jsonstr' else 60000
        for raw in stream(path, fmt, limit):
            st['read'] += 1
            t = C.strip_controls(raw).replace('\r\n', '\n')
            if not ok_text(t, lang, dom):
                st['short_or_junk'] += 1; continue
            h = C.doc_hash(t)
            if h in seen_hash:
                st['dup'] += 1; continue
            seen_hash.add(h)
            nb = C.nbytes(t)
            # longest bucket first so long documents go where they are scarce
            dest = None
            for b in ('b16k', 'b4k', 'b1k'):
                if b in need and len(rows[b]) < need[b] and nb >= (BUCKET_BYTES[b] * (1.0 if b != 'b1k' else 0.0)):
                    dest = b; break
            if dest is None and len(pool) < n_probe:
                dest = 'pool'
            if dest is None:
                if all(len(rows[b]) >= need[b] for b in need):
                    break
                continue
            start = 0.15 if dom in ('books', 'edu_books', 'science_edu', 'science_papers') and dest != 'pool' else 0.0
            w = window(t, BUCKET_BYTES.get(dest, 30000), start) if dest != 'pool' else C.cut_bytes(t, 30000)
            if C.hits(tab, w):
                st['bench_13gram'] += 1; continue
            r = dict(id=f'{sl}:{dest}:{st["read"] - 1}', text=w, slice=sl, lang=lang, domain=dom, bucket=dest, src=f'{path}#line{st["read"] - 1}',
                     contam=contam)
            if dest == 'pool':
                pool.append(r); st['probe_pool'] += 1
            else:
                rows[dest].append(r); st['kept'][dest] += 1; st['bytes'][dest] += C.nbytes(w); doc_hashes.append(C.doc_hash(w))
            all_text.append(w)
        for b, rr in rows.items():
            if rr:
                p = f'{a.out}/lm/{sl}.{b}.jsonl'; C.write_jsonl(p, rr)
        pools[sl] = pool; man['slices'][sl] = dict(path=path, lang=lang, domain=dom, contam=contam, **st)
        print('SLICE', sl, json.dumps(st), flush=True)

    # ------------------------------------------------------------------ probes
    def keep(items, fields):
        out, dropped = [], 0
        for it in items:
            txt = ' '.join(str(it[f]) if not isinstance(it[f], list) else ' '.join(map(str, it[f])) for f in fields if it.get(f) is not None)
            if C.hits(tab, txt):
                dropped += 1; continue
            out.append(it); all_text.append(txt)
        return out, dropped

    def emit(name, items, fields, note):
        items, dropped = keep(items, fields)
        C.write_jsonl(f'{a.out}/probes/{name}.jsonl', items)
        man['probes'][name] = dict(n=len(items), bench_13gram_dropped=dropped, note=note)
        print('PROBE', name, len(items), 'dropped', dropped, flush=True)
        return items

    proc = {'all_lineages': 'unseen: generated procedurally on build day (seeded); answers verified by code'}
    math = emit('math_verified', P.math_items(rng, sc(a.n_math), 0.35), ['question', 'steps'],
                'procedural word problems (10 families, en 65% / zh 35%): step NLL, numeric-result NLL, answer NLL, '
                'contrastive (one step wrong / answer wrong), 4-way answer MC; contam=' + json.dumps(proc))
    emit('chat_end', P.chat_end_items(math[:sc(800)]), ['user', 'steps'],
         'chat stop probe on the maths items: log P(END) right after the answer line vs after the first step')
    emit('code_pairs', P.code_pair_items(rng, sc(a.n_codepair)), ['prompt', 'good', 'bad'],
         'Python functions from 12 templates with fresh names: correct body vs a corrupted body that FAILS the tests '
         '(checked by execution at build time); also the bare-`pass` stub margin')
    cdocs = pools.get('code_py', [])
    emit('code_functions', P.code_fn_items(cdocs, rng, sc(500)), ['prefix', 'body'],
         'held-out real Python functions (ast): body bits-per-byte, next-line exact match (greedy), `pass`-stub preference')
    know_docs = pools.get('wiki_en', []) + pools.get('books_en', [])[:sc(60)]
    cl_y_en = P.cloze_items(pools.get('wiki_en', []), rng, sc(700), 'year')
    cl_y_zh = P.cloze_items(pools.get('wiki_zh', []), rng, sc(900), 'year')
    cl_e_en = P.cloze_items(know_docs, rng, sc(700), 'entity')
    cl = emit('cloze_mc', cl_y_en + cl_y_zh + cl_e_en, ['ctx', 'options', 'rest'],
              'number (year) and entity cloze from held-out encyclopedic / book text, 4 options (gold + 3 same-type '
              'distractors): MC accuracy (sum and per-byte) and gold-span bits per byte')
    emit('fact_pairs', P.fact_pairs(cl), ['ctx', 'good', 'bad'],
         'contrastive facts: whole sentence remainder with the true year/entity vs a swapped one (pairwise accuracy, margin)')
    eot_docs = []
    for sl in ('wiki_en', 'wiki_zh', 'edu_en', 'code_py', 'math_en', 'science_en'):
        eot_docs += P.eot_items(pools.get(sl, []), rng, sc(200))
    emit('eot_doc', eot_docs, ['text'], 'whole short documents: log P(EOT) at the true end vs at a mid-document line break; AUC')
    rep_docs = []
    for sl in ('wiki_en', 'edu_en', 'wiki_zh', 'books_en', 'edubooks_en', 'science_en'):
        rep_docs += P.rep_items(pools.get(sl, []), rng, sc(180))
    emit('repetition', rep_docs, ['sents', 'true_next'],
         'repetition propensity: continuation = repeat the last sentence (loop) vs the true next sentence, after 0 / 1 / 2 repeats')

    # ------------------------------------------------------------------ blocklists, manifest
    grams = [C.ngrams(t) for t in all_text]
    bl = np.unique(np.concatenate([g for g in grams if len(g)])) if grams else np.empty(0, np.uint64)
    np.save(f'{a.out}/valsuite_13gram.npy', bl); np.save(f'{a.out}/valsuite_doc_hashes.npy', np.unique(np.array(doc_hashes, dtype=np.uint64)))
    man['blocklist_ngrams'] = int(len(bl))
    tot = 0
    for f in sorted(glob.glob(f'{a.out}/**/*.jsonl', recursive=True)) + sorted(glob.glob(f'{a.out}/*.npy')):
        s = os.path.getsize(f); tot += s
        man['files'][os.path.relpath(f, a.out)] = dict(bytes=s, sha256=C.sha256_file(f))
    man['total_bytes'] = tot
    json.dump(man, open(f'{a.out}/manifest.json', 'w'), indent=1, ensure_ascii=False)
    print('DONE total_bytes', tot, 'blocklist', len(bl), flush=True)


if __name__ == '__main__':
    main()
