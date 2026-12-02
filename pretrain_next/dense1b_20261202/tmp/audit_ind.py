import numpy as np, glob, json, random, re, collections
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
random.seed(20261202)
parts = sorted(glob.glob('/opt/fd1t/reels_s1/web_misc_c002/part-*.u16'))
print('parts', len(parts), json.load(open('/opt/fd1t/reels_s1/web_misc_c002/CHUNK.json'))['stats'])
docs = []
for p in random.sample(parts, min(4, len(parts))):
    a = np.memmap(p, np.uint16, 'r'); e = np.flatnonzero(a == 0); 
    for i in random.sample(range(len(e) - 1), 15):
        docs.append(tok.decode(a[e[i] + 1:e[i + 1]].tolist()))
seo = re.compile(r'(click here|buy now|best .* in 20\d\d|top \d+ |we offer|contact us|call us|free shipping|discount|our services|lorem)', re.I)
n_seo = sum(bool(seo.search(d)) for d in docs)
lens = [len(d) for d in docs]
print('sampled', len(docs), 'median_chars', int(np.median(lens)), 'seo_marker_docs', n_seo)
for i, d in enumerate(docs[:24]):
    print(f'\n=== doc {i} chars={len(d)}\n' + d[:500].replace('\n', ' / '))
