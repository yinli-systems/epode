"""Tokenizer training sample drawn from the 7B mix itself: every kept domain contributes text in proportion to its mix
weight (mean of the stable and decay phases), decoded losslessly from its bpe49152 reels. 1% of documents go to a
held-out set used only for evaluation. usage: tok_sample17.py <mix.env> <out_dir> [total_GB]"""
import glob, json, os, random, re, sys
import numpy as np
from tokenizers import Tokenizer
ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels', '/opt/keyframe-v12-20261106/reels']
env, out = sys.argv[1], sys.argv[2]; total = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
txt = open(env).read().replace('\\\n', '')
mix = {}
for var in ('KF_MIX', 'KF_DECAY_MIX'):
    spec = re.search(var + r'="([^"]+)"', txt).group(1)
    for item in spec.split(','):
        n, w = item.split('='); mix.setdefault(n, []).append(float(w))
weights = {n: sum(ws) / 2 for n, ws in mix.items()}
s = sum(weights.values()); weights = {n: w / s for n, w in weights.items()}
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok/bpe49152.json')
os.makedirs(out, exist_ok=True); rng = random.Random(17)
fs, fh = open(f'{out}/sample.jsonl', 'w'), open(f'{out}/heldout.jsonl', 'w')
report = {}
for name, w in sorted(weights.items(), key=lambda x: -x[1]):
    files = next((sorted(glob.glob(f'{r}/{name}/*.u16')) for r in ROOTS if glob.glob(f'{r}/{name}/*.u16')), [])
    if not files: report[name] = 'missing'; continue
    want = max(2e6, w * total * 1e9); got = 0; docs = 0; rng.shuffle(files)
    for f in files:
        a = np.memmap(f, dtype=np.uint16, mode='r')
        if a.size < 4: continue
        start = rng.randrange(0, max(1, a.size - 4_000_000)); chunk = np.asarray(a[start:start + 4_000_000]).astype(np.int64)
        cut = np.flatnonzero(chunk == 0)
        for i in range(len(cut) - 1):
            ids = chunk[cut[i] + 1:cut[i + 1]]
            if len(ids) < 16: continue
            t = tok.decode(ids.tolist(), skip_special_tokens=False)
            rec = json.dumps({'d': name, 't': t}, ensure_ascii=False) + '\n'
            if rng.random() < .01: fh.write(rec)
            else:
                fs.write(rec); got += len(t.encode()); docs += 1
            if got >= want: break
        if got >= want: break
    report[name] = dict(weight=round(w, 4), MB=round(got / 1e6, 1), docs=docs)
    print('SAMPLED', name, report[name], flush=True)
json.dump(report, open(f'{out}/report.json', 'w'), indent=1); print('SAMPLE_DONE')

