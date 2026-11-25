"""2026-11-25: multilingual SFT slice from the human-annotated Aya dataset (Apache-2.0) -> data/big/aya_sel.jsonl.
Target languages only (Chinese simplified/traditional, Japanese, Korean, German, French, Spanish, Russian, Portuguese, Italian,
Hindi, Thai, Turkish, Vietnamese, Indonesian; no Arabic), answers long enough to be a real reply (>= 40 chars, CJK >= 15),
no repeated n-grams, the answer's script matches the question's, exact duplicates removed, at most 1500 per language."""
import pyarrow.parquet as pq, json, re, random, collections, hashlib
R = random.Random(25)
LANGS = {'Simplified Chinese': 'cjk', 'Traditional Chinese': 'cjk', 'Japanese': 'cjk', 'Korean': 'hangul', 'German': 'latin', 'French': 'latin',
         'Spanish': 'latin', 'Russian': 'cyr', 'Portuguese': 'latin', 'Italian': 'latin', 'Hindi': 'deva', 'Thai': 'thai', 'Turkish': 'latin',
         'Vietnamese': 'latin', 'Indonesian': 'latin'}
SCRIPT = dict(cjk=r'[぀-ヿ㐀-鿿]', hangul=r'[가-힯]', cyr=r'[Ѐ-ӿ]', deva=r'[ऀ-ॿ]', thai=r'[฀-๿]', latin=r'[A-Za-zÀ-ɏ]')
def share(t, s): return len(re.findall(SCRIPT[s], t)) / max(1, len(re.sub(r'\s', '', t)))
def loop(t):
    w = t.split() if share(t, 'cjk') < 0.2 else list(t); n = 6 if share(t, 'cjk') < 0.2 else 10
    g = collections.Counter(tuple(w[i:i + n]) for i in range(0, max(0, len(w) - n), 2)); return bool(g) and g.most_common(1)[0][1] >= 4
t = pq.read_table('/opt/saga_loop/dl/aya/data/train-00000-of-00001.parquet').to_pandas()
t = t[t.language.isin(LANGS)].sample(frac=1, random_state=25)
out, st, seen = collections.defaultdict(list), collections.Counter(), set()
for r in t.itertuples():
    q, a, s = str(r.inputs).strip(), str(r.targets).strip(), LANGS[r.language]
    minlen = 15 if s in ('cjk', 'hangul', 'thai') else 40
    if len(a) < minlen: st['short'] += 1; continue
    if loop(a): st['loop'] += 1; continue
    if s != 'latin' and share(a, s) < 0.3 and share(q, s) > 0.3: st['script'] += 1; continue
    h = hashlib.md5((q + '\x00' + a).encode()).hexdigest()
    if h in seen: st['dup'] += 1; continue
    seen.add(h)
    if len(out[r.language]) >= 1500: st['cap'] += 1; continue
    out[r.language].append(dict(messages=[dict(role='user', content=q), dict(role='assistant', content=a)], src='aya_' + r.language_code))
rows = [x for v in out.values() for x in v]; R.shuffle(rows)
with open('/opt/saga_loop/data/big/aya_sel.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('AYA_SEL', len(rows), {k: len(v) for k, v in out.items()}, 'dropped', dict(st))
