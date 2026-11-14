# 20 random decoded documents per domain for manual review -> /opt/t18/weak/review30/<domain>.md
import glob, os, random, numpy as np
from tokenizers import Tokenizer
tk = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); os.makedirs('/opt/t18/weak/review30', exist_ok=True)
DOM = {'aqua30': '/opt/t18/weak/reason30/out/w*/aqua30', 'med30': '/opt/t18/weak/reason30/out/w*/med30',
       'rev30': '/opt/t18/weak/reason30/out/w*/rev30', 'dis30': '/opt/t18/weak/reason30/out/w*/dis30',
       'long30': '/opt/t18/weak/reason30/out/w*/long30', 'moral30': '/opt/t18/weak/reason30/out/w*/moral30',
       'yn30': '/opt/t18/weak/reason30/out/w*/yn30', 'law29': '/opt/t18/weak/law29/out/w*/law29'}
rng = random.Random(30)
for dom, pat in DOM.items():
    parts = sorted(glob.glob(pat + '/part_*.u16'))
    if not parts: print('missing', dom); continue
    docs = []
    for p in rng.sample(parts, min(3, len(parts))):
        a = np.fromfile(p, dtype=np.uint16); cut = np.where(a == 0)[0]
        idx = rng.sample(range(len(cut) - 1), min(40, len(cut) - 1))
        docs += [tk.decode(a[cut[i] + 1:cut[i + 1]].tolist()) for i in idx if cut[i + 1] > cut[i] + 1]
    rng.shuffle(docs)
    with open(f'/opt/t18/weak/review30/{dom}.md', 'w') as f:
        f.write(f'# {dom}: 20 random documents (decoded from the written reels)\n\n')
        for k, t in enumerate(docs[:20]):
            f.write(f'## {k + 1}\n\n```text\n{t[:3000]}{" [...]" if len(t) > 3000 else ""}\n```\n\n')
    print(dom, len(docs[:20]))
