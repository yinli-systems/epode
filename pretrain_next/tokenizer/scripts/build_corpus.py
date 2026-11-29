"""Build (1) the balanced held-out evaluation corpus (one jsonl per domain, {"t": text}), (2) the tokenizer-training sample
and (3) a disjoint LM-proxy training stream, from raw/ (public downloads) plus the v12 held-out set used by pretrain_next/checks.
Splits are disjoint by row (held-out rows first, then LM rows, then tokenizer rows); exact duplicates (md5 of NFC text) dropped
everywhere. Literal control strings (<|eot|> etc.) are removed from every text, as build_reels_next.py does.
usage: build_corpus.py [scale=1.0]"""
import collections, glob, hashlib, io, json, os, random, re, sys, unicodedata
import pyarrow.parquet as pq

ROOT = '/opt/pretrain_next/tokenizer'
RAW, OUT = f'{ROOT}/raw', f'{ROOT}/corpus'
V12H = '/opt/keyframe-v12-20261106/tok/heldout'
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
CONTROL = ('<|eot|>', '<|user|>', '<|assistant|>', '<|system|>', '<|reserved_0|>', '<|end|>', '<|im_start|>', '<|im_end|>',
           '<|endoftext|>', '<|think|>', '<|/think|>', '<|image|>', '<|audio|>', '<|video|>') + tuple(f'<|reserved_{i}|>' for i in range(1, 23))
HELD_MB, LM_SHARE = 1.0, 0.13      # held-out MB per domain; LM stream = 13% of the tokenizer-sample bytes
CODE_LANGS = ['Python', 'C', 'C++', 'Java', 'JavaScript', 'TypeScript', 'GO', 'Rust', 'Shell', 'SQL', 'HTML', 'PHP', 'C#', 'Ruby', 'TeX']
CODE_W = {'Python': .26, 'C++': .10, 'Java': .09, 'JavaScript': .09, 'C': .08, 'TypeScript': .05, 'GO': .05, 'Rust': .04, 'C#': .05, 'Shell': .03,
          'SQL': .03, 'HTML': .04, 'PHP': .04, 'Ruby': .02, 'TeX': .02, 'Markdown': .02, 'CSS': .01}   # cap per language (share of code bytes)

seen = set()


def clean(t):
    for s in CONTROL:
        if s in t: t = t.replace(s, '')
    return t


def novel(t):
    h = hashlib.md5(unicodedata.normalize('NFC', t).strip().encode()).digest()
    if h in seen: return False
    seen.add(h); return True


def rows_parquet(pattern, fn, seed):
    files = sorted(glob.glob(f'{RAW}/{pattern}', recursive=True))
    rng = random.Random(seed)
    for f in files:
        pf = pq.ParquetFile(f)
        groups = list(range(pf.num_row_groups)); rng.shuffle(groups)
        for g in groups:
            for r in pf.read_row_group(g).to_pylist():
                t = fn(r)
                if t: yield t


def rows_zst(pattern):
    import zstandard
    for f in sorted(glob.glob(f'{RAW}/{pattern}', recursive=True)):
        with open(f, 'rb') as fh:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding='utf-8'):
                yield json.loads(line)['text']


def chat_text(msgs):
    return '\n\n'.join(f"{m['role'].capitalize()}: {m['content']}" for m in msgs)


def take(it, mb, maxchars, filt=None):
    out, got = [], 0
    for t in it:
        t = clean(t)[:maxchars]
        if len(t) < 200 and not filt == 'short_ok': continue
        if not novel(t): continue
        out.append(t); got += len(t.encode())
        if got >= mb * 1e6: break
    return out


def write(path, xs, d=None):
    with open(path, 'w') as f:
        for x in xs: f.write(json.dumps({'d': d, 't': x} if d else {'t': x}, ensure_ascii=False) + '\n')


txt = lambda r: r.get('text')
# source -> (iterator factory, tokenizer-sample MB at scale 1, held-out domain name or None)
SRC = {
    'en_web': (lambda: rows_parquet('en_fwedu/**/013_*.parquet', txt, 1), 700),
    'en_wiki': (lambda: rows_parquet('en_wiki/**/*.parquet', txt, 2), 250),
    'zh_web': (lambda: rows_parquet('zh_web/**/*.parquet', txt, 3), 350),
    'zh_wiki': (lambda: rows_parquet('zh_wiki/**/*.parquet', txt, 4), 200),
    'ar_web': (lambda: rows_parquet('ar_web/**/*.parquet', txt, 5), 220),
    'ar_wiki': (lambda: rows_parquet('ar_wiki/**/*.parquet', txt, 6), 130),
    'ar_books': (lambda: rows_parquet('ar_books/**/*.parquet', lambda r: r.get('ChapterText'), 7), 60),
    'ar_news': (lambda: rows_parquet('ar_news/**/*.parquet', lambda r: r.get('Article'), 8), 60),
    'math_arxiv': (lambda: rows_zst('math_arxiv/arxiv/train/*.zst'), 200),
    'math_owm': (lambda: rows_parquet('math_owm/**/*.parquet', txt, 9), 120),
    'math_fine': (lambda: rows_parquet('math_fine/**/*.parquet', txt, 10), 120),
    'chat_tulu': (lambda: rows_parquet('chat_tulu/**/*.parquet', lambda r: chat_text(r['messages']), 11), 50),
    'chat_aya': (lambda: rows_parquet('chat_aya/**/*.parquet', lambda r: f"User: {r['inputs']}\n\nAssistant: {r['targets']}", 12), 20),
}
HELD_FROM_TEST = {'zh_web': lambda: rows_parquet('zh_web_test/**/*.parquet', txt, 13), 'ar_web': lambda: rows_parquet('ar_web_test/**/*.parquet', txt, 14),
                  'math_arxiv': lambda: rows_zst('math_arxiv_test/arxiv/test/*.zst'), 'en_web': lambda: rows_parquet('en_fwedu/**/000_*.parquet', txt, 15)}


def main():
    os.makedirs(f'{OUT}/heldout', exist_ok=True)
    report = collections.OrderedDict(); tok_f = open(f'{OUT}/tok_train.jsonl', 'w'); lm_f = open(f'{OUT}/lm_train.jsonl', 'w')
    # v12 held-out domains first (they define "v12 heldout" in pretrain_next/checks); they are excluded from every training file
    for f in sorted(glob.glob(f'{V12H}/*.jsonl')):
        d = 'v12_' + os.path.basename(f)[:-6]
        xs = take((json.loads(l) if isinstance(json.loads(l), str) else json.loads(l).get('text', '') for l in open(f)), HELD_MB, 12000, 'short_ok')
        write(f'{OUT}/heldout/{d}.jsonl', xs); report[d] = dict(held_docs=len(xs), held_MB=round(sum(len(x.encode()) for x in xs) / 1e6, 2))
    for name, (fac, mb) in SRC.items():
        if name in HELD_FROM_TEST:
            held = take(HELD_FROM_TEST[name](), HELD_MB, 12000); it = fac()
        else:
            it = fac(); held = take(it, HELD_MB, 12000)
        write(f'{OUT}/heldout/{name}.jsonl', held)
        lm = take(it, mb * SCALE * LM_SHARE, 30000); tr = take(it, mb * SCALE, 30000)
        for x in lm: lm_f.write(json.dumps({'d': name, 't': x}, ensure_ascii=False) + '\n')
        for x in tr: tok_f.write(json.dumps({'d': name, 't': unicodedata.normalize('NFC', x)}, ensure_ascii=False) + '\n')
        report[name] = dict(held_docs=len(held), lm_MB=round(sum(len(x.encode()) for x in lm) / 1e6, 1), tok_MB=round(sum(len(x.encode()) for x in tr) / 1e6, 1))
        print('SRC', name, report[name], flush=True)
    # code: held-out per language from one shard, training from the other shards with a per-language cap
    held_shard = 'code_gh/data/train-00877-of-00880.parquet'
    byl = collections.defaultdict(list)
    for r in pq.read_table(f'{RAW}/{held_shard}').to_pylist():
        if r['language'] in CODE_LANGS: byl[r['language']].append(r['code'])
    for lang in CODE_LANGS:
        d = 'code_' + lang.lower().replace('++', 'pp').replace('#', 'sharp')
        random.Random(lang).shuffle(byl[lang]); held = take(iter(byl[lang]), HELD_MB * 0.6, 12000)
        write(f'{OUT}/heldout/{d}.jsonl', held); report[d] = dict(held_docs=len(held))
    want, got = 550e6 * SCALE, collections.Counter(); lm_want, lm_got = want * LM_SHARE, 0
    for f in sorted(glob.glob(f'{RAW}/code_gh/data/*.parquet')):
        if f.endswith(held_shard.split('/')[-1]): continue
        for r in pq.read_table(f).to_pylist():
            t = clean(r['code'])[:30000]
            if len(t) < 200 or not novel(t): continue
            b = len(t.encode()); lang = r['language']
            if lm_got < lm_want:
                lm_f.write(json.dumps({'d': 'code', 't': t}, ensure_ascii=False) + '\n'); lm_got += b; continue
            if got[lang] + b > CODE_W.get(lang, 0.005) * want: continue
            tok_f.write(json.dumps({'d': 'code', 't': unicodedata.normalize('NFC', t)}, ensure_ascii=False) + '\n'); got[lang] += b
            if sum(got.values()) >= want: break
        if sum(got.values()) >= want: break
    report['code'] = dict(tok_MB=round(sum(got.values()) / 1e6, 1), lm_MB=round(lm_got / 1e6, 1), by_lang={k: round(v / 1e6, 1) for k, v in got.most_common()})
    # chat / numbers held-out domains
    gsm = pq.read_table(f'{RAW}/num_gsm8k/main/train-00000-of-00001.parquet').to_pylist()
    write(f'{OUT}/heldout/num_gsm8k.jsonl', [r['question'] + '\n' + r['answer'] for r in gsm[:2500]])
    numweb = []
    for l in open(f'{OUT}/heldout/en_web.jsonl'):
        for para in json.loads(l)['t'].split('\n'):
            if len(para) > 80 and sum(c.isdigit() for c in para) / len(para) > 0.12: numweb.append(para)
    for l in open(f'{OUT}/heldout/v12_math_web.jsonl'):
        for para in json.loads(l)['t'].split('\n'):
            if len(para) > 80 and sum(c.isdigit() for c in para) / len(para) > 0.15: numweb.append(para)
    write(f'{OUT}/heldout/num_web.jsonl', numweb); report['num_web'] = dict(held_docs=len(numweb))
    tok_f.close(); lm_f.close()
    json.dump(report, open(f'{OUT}/build_report.json', 'w'), indent=1, ensure_ascii=False)
    print('BUILD_DONE', json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
