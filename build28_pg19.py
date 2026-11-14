#!/usr/bin/env python3
"""pg19_28 (2026-11-14): whole public-domain books (PG-19 train, emozilla/pg19 parquet, Apache-2.0), for long coherent
continuation of narrative and expository text. Cleaning, from a 30-excerpt audit (20% bad before it):
  * hard line wraps joined into paragraphs, except verse / list / table blocks (most lines short): kept line by line
  * _italic_ underscores, [12] / [Footnote ...] markers, FOOTNOTES / transcriber-note lines, illustration tags removed;
    "--" -> em dash; runs of spaces collapsed
  * trailing advertisement / press-notice pages (a heading such as ADVERTISEMENTS in the last 15% of the book) cut
  * books with 5+ uses of a strong ethnic slur or 3+ of PG-19's <DWnn> masks dropped; other paragraphs holding a mask
    dropped; books under 20,000 characters dropped
Every book passes data19's 13-token decontamination (Writer). Worker 0 / 1 by the parity of the book url hash.
usage: KF19_ROOT=/opt/data27 KF19_TOK=<tokenizer> build28_pg19.py control | pilot <n> | build <shard indices e.g. 0,2,4>"""
import glob, hashlib, json, os, random, re, sys, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
import pyarrow.parquet as pq
R = '/opt/data28/raw/pg19'; NAME = 'pg19_28'

UNDER = re.compile(r'(?<![\w_])_([^_\n]{1,200}?)_(?![\w_])')
FOOTREF = re.compile(r'\[(?:\d{1,3}|[A-Z]|Footnote[^\]]{0,400}|Illustration[^\]]{0,300}|Sidenote[^\]]{0,200})\]')
DROPLINE = re.compile(r'(?i)^\s*(FOOTNOTES?:?|\[?Transcriber\'?s? note.*|Produced by .*|E-text prepared by .*|\[Illustration.*)\s*$')
ADS = re.compile(r'(?m)^\s*(ADVERTISEMENTS?|PRESS NOTICES|OPINIONS OF THE PRESS|BOOKS BY THE SAME AUTHOR|BY THE SAME AUTHOR|NEW BOOKS|NEW AND RECENT BOOKS|CATALOGUE OF [A-Z ]+)\s*\.?\s*$')
DW = re.compile(r'<DW\d+>')       # PG-19's own masks of offensive words: the passage around them is dropped
SLUR = re.compile(r'(?i)\b(nigg(?:er|ers|ah|ahs)|darkey|darkies|darky|chinam[ae]n|kikes?|dagoes|dagos|wops|redskins?|squaws?|boche)\b')

def block_is_verse(lines):
    lines = [l for l in lines if l.strip()]
    if len(lines) < 3: return False
    short = sum(1 for l in lines if len(l.strip()) < 55)
    return short / len(lines) >= 0.6

def clean(text):
    text = text.replace('\r', '')
    n = len(text); m = None
    for x in ADS.finditer(text):
        if x.start() > 0.85 * n: m = x; break
    if m: text = text[:m.start()]
    out = []
    for blk in re.split(r'\n\s*\n', text):
        lines = [l for l in blk.split('\n') if not DROPLINE.match(l)]
        if not any(l.strip() for l in lines): continue
        if DW.search(blk): continue
        if block_is_verse(lines): b = '\n'.join(l.rstrip() for l in lines if l.strip())
        else: b = ' '.join(l.strip() for l in lines if l.strip())
        b = FOOTREF.sub('', b); b = UNDER.sub(r'\1', b); b = b.replace('--', '—'); b = re.sub(r'[ \t]{2,}', ' ', b).strip()
        if b: out.append(b)
    return '\n\n'.join(out)

def keep_book(text):
    if len(text) < 20000: return False, 'short'
    if len(SLUR.findall(text)) >= 5: return False, 'slurs'
    if len(DW.findall(text)) >= 3: return False, 'masked_words'
    return True, 'kept'

def control():
    verse = 'The sea is calm to-night,\nThe tide is full, the moon lies fair\nUpon the straits; on the French coast the light\nGleams and is gone.\n\n'
    prose = ('It was a bright cold day in April, and the clocks were striking thirteen. Winston Smith, his chin nuzzled\ninto his breast in an effort to escape the vile wind, slipped quickly through the glass doors of\nVictory Mansions, though not quickly enough to prevent a swirl of gritty dust from entering along\nwith him.[12] He said _nothing_ at all--and went in.\n\n')
    book = prose * 400 + verse + 'ADVERTISEMENTS\n\nNew novels by the same publisher, price six shillings.\n'
    c = clean(book)
    checks = {'verse kept as lines': 'night,\nThe tide' in c, 'prose joined': 'nuzzled into his breast' in c, 'footnote mark gone': '[12]' not in c,
              'underscore gone': '_nothing_' not in c and 'said nothing at all' in c, 'dash': '—and went' in c, 'ads cut': 'shillings' not in c,
              'slur book dropped': not keep_book(prose * 300 + ' the niggers ' * 6)[0], 'clean book kept': keep_book(c)[0], 'masked book dropped': not keep_book(prose * 300 + ' a <DW12> ' * 3)[0],
              'masked passage dropped': '<DW' not in clean(prose * 300 + 'He met a <DW7> at the gate.\n\n' + prose)}
    ok = all(checks.values()); print('CONTROL pg19:', 'ok' if ok else 'FAILED', {k: v for k, v in checks.items() if not v}, flush=True)
    return ok

def shards():
    return sorted(glob.glob(f'{R}/data/train-*.parquet'))

if __name__ == '__main__':
    if not control(): raise SystemExit('positive control failed')
    mode = sys.argv[1]
    if mode == 'control': sys.exit(0)
    if mode == 'pilot':
        rows = pq.read_table(shards()[0]).to_pylist(); rng = random.Random(28); out = []; st = collections.Counter()
        for r in rows:
            ok, why = keep_book(r['text']); st[why] += 1
            if not ok: continue
            c = clean(r['text']); paras = c.split('\n\n')
            if len(paras) < 40: continue
            i = rng.randrange(len(paras) - 12)
            out.append(dict(title=r['short_book_title'][:80], year=r['publication_date'], text='\n\n'.join(paras[i:i + 12])[:2400]))
        rng.shuffle(out); print('PILOT books', dict(st), flush=True)
        with open('/opt/data28/raw/pg19_pilot_clean.jsonl', 'w') as f:
            for x in out[:int(sys.argv[2])]: f.write(json.dumps(x, ensure_ascii=False) + '\n')
        sys.exit(0)
    sys.path[:0] = [p for p in ('/opt/t18', '/opt/keyframe-v12-20261106') if os.path.exists(p + '/data19.py')][:1]
    import data19 as D
    from huggingface_hub import hf_hub_download, list_repo_files
    fs = sorted(f for f in list_repo_files('emozilla/pg19', repo_type='dataset') if f.startswith('data/train-'))
    decon = D.Decon(); W = {}
    for k in (0, 1):
        w = D.Writer(NAME, decon); w.dir = f'{D.OUT}/w{k}/{NAME}'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    st = collections.Counter()
    for i in [int(x) for x in sys.argv[2].split(',')]:
        p = hf_hub_download('emozilla/pg19', fs[i], repo_type='dataset', local_dir=R)
        for r in pq.read_table(p).to_pylist():
            ok, why = keep_book(r['text']); st[why] += 1
            if not ok: continue
            c = clean(r['text']); W[hashlib.md5((r['url'] or r['short_book_title']).encode()).digest()[0] & 1].add(c)
        if i > 0: os.remove(p)                                      # temporary download (shard 0 is kept for the pilot)
        print('PG19 shard', i, dict(st), flush=True)
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    json.dump(dict(out, books=st), open(f'{D.OUT}/_stats28_{NAME}.json', 'w'), indent=1)
    print('DOMAIN', NAME, json.dumps(out), json.dumps(st), flush=True); print('BUILD28_PG19_DONE', flush=True)
