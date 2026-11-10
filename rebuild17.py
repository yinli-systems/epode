#!/usr/bin/env python3
"""Rebuild the kept Epode data with the 65K tokenizer: exact global dedup, 13-gram decontamination against every
base-model test set, lossless re-tokenization. Runs per pod on that pod's shards (each DiLoCo worker trains on its own).

  dedup   hash every document's bpe49152 ids (identical text gives identical ids, so no decoding is needed); domains are
          ranked by mix weight and a duplicate is kept only in the highest-ranked domain where it appears
  index   every test text (/opt/evals17/decon/*.txt, /opt/evals17/decontam17.txt, the harness eval files) encoded with
          bpe65536_r1 -> sorted uint64 hashes of all 13-token windows
  build   per source file: decode 49K -> text -> encode 65K; drop exact duplicates and any document sharing a 13-token
          window with a test text; write <out>/<domain>/<file>.u16 (documents separated by id 0)
  bench   the JSONL format data from build_bench17.py (already decontaminated per item) encoded into <out>/<domain>/
usage: rebuild17.py dedup|index|build|bench --out /opt/data17/reels65 [--workers 16]
"""
import argparse, glob, hashlib, json, os, re, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

R = '/opt/keyframe-v12-20261106'
ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels', f'{R}/reels']
T49, T65 = f'{R}/tok/bpe49152.json', f'{R}/tok17/bpe65536_r1.json'
N = 13


def mix_weights():
    """Domain -> weight over every mix we keep (7B stable+decay, E06 mid16, 1B mid15, 500M mid14/14b)."""
    w = {}
    txt = open(f'{R}/mix7b.env').read().replace('\\\n', '')
    for var in ('KF_MIX', 'KF_DECAY_MIX'):
        for it in re.search(var + r'="([^"]+)"', txt).group(1).split(','):
            d, v = it.split('='); w[d] = w.get(d, 0) + float(v)
    for f in ('e06_mid16.env', 'launch_mid15.sh', 'launch_mid14.sh', 'launch_mid14b.sh'):
        p = f'{R}/{f}'
        if not os.path.exists(p): continue
        for d, v in re.findall(r'([a-z][a-z0-9_]+)=\.?([0-9.]+)', open(p).read()):
            try: w.setdefault(d, 0.0); w[d] += 1e-6 * float(v)          # mid-training-only domains rank below 7B-mix domains
            except ValueError: pass
    return w


def domain_files(d):
    for r in ROOTS:
        fs = sorted(f for f in glob.glob(f'{r}/{d}/*.u16') if os.path.getsize(f) >= 2)   # empty shards cannot be mmapped
        if fs: return fs
    return []


def docs_of(path):
    a = np.memmap(path, dtype=np.uint16, mode='r')
    cut = np.flatnonzero(np.asarray(a) == 0)
    if len(cut) == 0 or cut[0] != 0:
        cut = np.concatenate([[-1], cut])
    return a, cut


def hash_file(path):
    a, cut = docs_of(path)
    out = []
    for i in range(len(cut)):
        s = cut[i] + 1; e = cut[i + 1] if i + 1 < len(cut) else len(a)
        if e - s >= 1:
            out.append(int.from_bytes(hashlib.blake2b(np.asarray(a[s:e]).tobytes(), digest_size=8).digest(), 'little'))
    return path, np.array(out, dtype=np.uint64)


def ngram_hashes(ids):
    ids = np.asarray(ids, dtype=np.uint64)
    if len(ids) < N:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(len(ids) - N + 1, dtype=np.uint64)
    for i in range(N):
        h = h * np.uint64(1000003) + ids[i:len(ids) - N + 1 + i] + np.uint64(1)
    return h


def cmd_dedup(a):
    w = mix_weights(); doms = sorted([d for d in w if domain_files(d)], key=lambda d: -w[d])
    jobs = [(d, f) for d in doms for f in domain_files(d)]
    print('DEDUP domains', len(doms), 'files', len(jobs), flush=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for path, hs in ex.map(hash_file, [f for _, f in jobs], chunksize=4):
            res[path] = hs
    allh = np.concatenate([res[f] for _, f in jobs]); _, first = np.unique(allh, return_index=True)
    keep = np.zeros(len(allh), dtype=bool); keep[first] = True
    os.makedirs(a.out, exist_ok=True); o = 0; stats = {}
    for d, f in jobs:
        n = len(res[f]); np.save(f"{a.out}/_keep_{d}__{os.path.basename(f)}.npy", keep[o:o + n])
        s = stats.setdefault(d, [0, 0]); s[0] += n; s[1] += int((~keep[o:o + n]).sum()); o += n
    json.dump({d: dict(docs=v[0], exact_dups=v[1], dup_pct=round(100 * v[1] / max(1, v[0]), 2)) for d, v in stats.items()},
              open(f'{a.out}/_dedup_stats.json', 'w'), indent=1)
    print('DEDUP_DONE docs', len(allh), 'duplicates', int((~keep).sum()), flush=True)


def cmd_index(a):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(T65); parts = []
    files = glob.glob('/opt/evals17/decon/*.txt') + ['/opt/evals17/decontam17.txt']
    for f in files:
        lines = [l for l in open(f, errors='ignore').read().splitlines() if len(l) >= 20]
        for e in t.encode_batch(lines, add_special_tokens=False):
            parts.append(ngram_hashes(e.ids))
    for f in (f'/opt/omni-tide-20261102/data/{x}' for x in ('keyframe_evalset_v4.json', 'keyframe_genevalset_v2.json', 'codeset.json')):
        if os.path.exists(f):
            txt = open(f).read()
            parts += [ngram_hashes(e.ids) for e in t.encode_batch([txt[i:i + 20000] for i in range(0, len(txt), 20000)], add_special_tokens=False)]
    idx = np.unique(np.concatenate(parts)); os.makedirs(a.out, exist_ok=True); np.save(f'{a.out}/_decon65_index.npy', idx)
    print('INDEX_DONE 13-token windows', len(idx), 'from', len(files), 'test files', flush=True)


_IDX = None
_SIG = None
_ITEMS = _NWIN = None
FRAC, MIN_WIN = 0.2, 2          # a document is contaminated by test item t if it shares >= max(MIN_WIN, FRAC * windows(t)) of t's windows


def build_file(job):
    global _IDX, _SIG, _ITEMS, _NWIN
    d, path, out = job
    from tokenizers import Tokenizer
    if _IDX is None:
        _IDX = np.load(f'{out}/_decon65_index.npy')
        if os.path.exists(f'{out}/_decon65_items.npy'):                 # per-item rule (decon_index17.py)
            _ITEMS, _NWIN = np.load(f'{out}/_decon65_items.npy'), np.load(f'{out}/_decon65_nwin.npy')
        _SIG = hashlib.sha256(_IDX.tobytes() + (f'item{FRAC},{MIN_WIN}'.encode() if _ITEMS is not None else b'')).hexdigest()[:16]
    t49, t65 = Tokenizer.from_file(T49), Tokenizer.from_file(T65)
    kp = f"{out}/_keep_{d}__{os.path.basename(path)}.npy"
    keep = np.load(kp) if os.path.exists(kp) else None
    a, cut = docs_of(path)
    os.makedirs(f'{out}/{d}', exist_ok=True); dst = f"{out}/{d}/{os.path.basename(path)}"
    if os.path.exists(dst) and os.path.getsize(dst) > 0 and os.path.exists(dst + '.idx') and open(dst + '.idx').read().strip() == _SIG:
        return d, 0, 0, 0, 0, 0                                         # resumable: done against this exact index
    n_in = n_dup = n_con = tok_in = tok_out = 0; buf = []; k = 0
    B = 2048
    spans = []
    for i in range(len(cut)):
        s = cut[i] + 1; e = cut[i + 1] if i + 1 < len(cut) else len(a)
        if e - s >= 1: spans.append((s, e))
    for b0 in range(0, len(spans), B):
        chunk = spans[b0:b0 + B]
        sel = []
        for j, (s, e) in enumerate(chunk):
            n_in += 1; tok_in += e - s
            if keep is not None and k + j < len(keep) and not keep[k + j]:
                n_dup += 1; continue
            sel.append((s, e))
        k += len(chunk)
        texts = t49.decode_batch([np.asarray(a[s:e]).tolist() for s, e in sel], skip_special_tokens=False)
        encs = [np.asarray(enc.ids, dtype=np.uint32) for enc in t65.encode_batch(texts, add_special_tokens=False)]
        hs = [np.unique(ngram_hashes(x)) for x in encs]                 # distinct windows per document
        allh = np.concatenate(hs) if hs else np.zeros(0, np.uint64)
        hit = np.zeros(len(encs), dtype=bool)
        if len(allh):                       # one sorted lookup per batch (np.isin would re-sort the whole index per call)
            pos = np.minimum(np.searchsorted(_IDX, allh), len(_IDX) - 1)
            bad = _IDX[pos] == allh
            if bad.any():
                owner = np.repeat(np.arange(len(encs)), [len(h) for h in hs])
                if _ITEMS is None:
                    hit[np.unique(owner[bad])] = True
                else:                       # contaminated only by a substantial share of one specific test item
                    di, it = owner[bad].astype(np.int64), _ITEMS[pos[bad]].astype(np.int64)
                    key, cnt = np.unique(di * (1 << 32) + it, return_counts=True)
                    kd, ki = key >> 32, key & ((1 << 32) - 1)
                    sub = cnt >= np.maximum(MIN_WIN, np.ceil(FRAC * _NWIN[ki]))
                    hit[np.unique(kd[sub])] = True
        for x, contaminated in zip(encs, hit):
            if contaminated:
                n_con += 1; continue
            buf.append(np.concatenate([[0], x])); tok_out += len(x)
    arr = np.concatenate(buf + [np.zeros(1, np.uint32)]) if buf else np.zeros(1, np.uint32)
    assert arr.max() < 65536
    arr.astype(np.uint16).tofile(dst + '.tmp'); os.replace(dst + '.tmp', dst)
    open(dst + '.idx', 'w').write(_SIG + '\n')
    return d, n_in, n_dup, n_con, tok_in, tok_out


def cmd_build(a):
    w = mix_weights(); doms = sorted([d for d in w if domain_files(d)], key=lambda d: -w[d])
    jobs = [(d, f, a.out) for d in doms for f in domain_files(d)]
    print('BUILD domains', len(doms), 'files', len(jobs), flush=True)
    st = {}; t0 = time.time(); done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for d, n_in, n_dup, n_con, ti, to in ex.map(build_file, jobs, chunksize=1):
            s = st.setdefault(d, [0, 0, 0, 0, 0]); s[0] += n_in; s[1] += n_dup; s[2] += n_con; s[3] += ti; s[4] += to; done += 1
            if done % 50 == 0:
                tin = sum(v[0] for v in st.values()); tcon = sum(v[2] for v in st.values()); tdup = sum(v[1] for v in st.values())
                print(f'BUILD progress {done}/{len(jobs)} files  {(time.time() - t0) / 60:.0f} min  docs {tin}  dup {tdup}  '
                      f'contaminated {tcon} ({100 * tcon / max(1, tin):.2f}%)', flush=True)
    json.dump({d: dict(docs=int(v[0]), exact_dups=int(v[1]), contaminated=int(v[2]), tokens49=int(v[3]), tokens65=int(v[4])) for d, v in st.items()},
              open(f'{a.out}/_build_stats.json', 'w'), indent=1)
    print('BUILD_DONE', flush=True)


def cmd_bench(a):
    from tokenizers import Tokenizer
    t65 = Tokenizer.from_file(T65)
    pats = os.environ.get('KF_BENCH_GLOB', '/opt/data17/bench17/b17_*.jsonl,/opt/data17/bench17b/b17_*.jsonl,/opt/data17/bench17c/b17c_*.jsonl')
    for f in sorted(x for p in pats.split(',') for x in glob.glob(p)):    # KF_BENCH_GLOB: encode only these (new domains beside a running trainer)
        d = os.path.basename(f)[:-6]; os.makedirs(f'{a.out}/{d}', exist_ok=True)
        docs = [json.loads(l)['text'] for l in open(f)]
        ids = [np.concatenate([[0], np.asarray(e.ids, dtype=np.uint32)]) for e in t65.encode_batch(docs, add_special_tokens=False)]
        np.concatenate(ids + [np.zeros(1, np.uint32)]).astype(np.uint16).tofile(f'{a.out}/{d}/bench.u16.tmp')
        os.replace(f'{a.out}/{d}/bench.u16.tmp', f'{a.out}/{d}/bench.u16')
        print('BENCH', d, len(docs), 'docs', sum(len(x) for x in ids), 'tokens', flush=True)
    print('BENCH_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    dict(dedup=cmd_dedup, index=cmd_index, build=cmd_build, bench=cmd_bench)[a.cmd](a)
