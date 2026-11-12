"""Re-check reels against the test-set indexes (data19.Decon: the 7B index of 46 base-model test sets + the frontier index) and
write a copy of each domain without the contaminated documents. Reads the tokenized reels, i.e. exactly what the trainer reads.
usage: KF19_ROOT=/opt/data20 decon_clean20.py OUT_ROOT DIR [DIR...]      -> OUT_ROOT/<domain>/<same file names>, report JSON"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data19 as D
out = sys.argv[1]; dec = D.Decon(); rep = {}; ex = {}
for d in sys.argv[2:]:
    name = os.path.basename(d.rstrip('/')); docs = hit = toks = kept_t = 0; os.makedirs(f'{out}/{name}', exist_ok=True)
    for f in sorted(glob.glob(d + '/*.u16')):
        a = np.fromfile(f, dtype=np.uint16); z = np.flatnonzero(a == 0)
        ds = [a[z[i] + 1:(z[i + 1] if i + 1 < len(z) else len(a))].astype(np.uint32) for i in range(len(z))]; ds = [x for x in ds if len(x)]
        keep = []
        for s in range(0, len(ds), 4096):
            h = dec.hits(ds[s:s + 4096])
            for x, bad in zip(ds[s:s + 4096], h):
                if bad:
                    hit += 1
                    if name not in ex: ex[name] = D.tok().decode(x.tolist())[:300]
                else: keep.append(np.concatenate([[0], x]).astype(np.uint16)); kept_t += len(x)
        docs += len(ds); toks += int(len(a))
        if keep: np.concatenate(keep + [np.zeros(1, np.uint16)]).tofile(f'{out}/{name}/{os.path.basename(f)}')
    rep[name] = dict(docs=docs, tokens=toks, contaminated=hit, kept_tokens=kept_t)
    print('DECON20', name, rep[name], flush=True)
json.dump(dict(domains=rep, first_example=ex), open(f'{out}/_decon_clean20.json', 'w'), indent=1, ensure_ascii=False)
print('DECON20_DONE', sum(v['contaminated'] for v in rep.values()), 'contaminated documents removed from', sum(1 for v in rep.values() if v['contaminated']), 'of', len(rep), 'domains')
