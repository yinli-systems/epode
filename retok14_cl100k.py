#!/usr/bin/env python3
"""Re-tokenize the mid-training reels for the E06 3.3B (tiktoken cl100k_base, EOT 100257) as uint32 reels.

Our reels are 49152-BPE uint16 streams, each document led by EOT (id 0) and never split across parts. Each document is
decoded back to text (byte-level BPE, lossless) and encoded with cl100k; output keeps the layout: ROOT/<domain>/<part>.u32,
each document led by 100257. Per domain, files are taken in a seeded shuffle until the domain's token quota is met
(quota = weight share of --total, times --margin), so small domains are converted whole and web domains are sampled.
usage: retok14_cl100k.py --src reels_mid --dst /opt/data14/reels_cl --mix "a=.1,b=.2" --total 2.5e9 [--workers 48]
"""
import argparse, glob, json, os, random, time
from multiprocessing import Pool
import numpy as np

TOK = '/opt/keyframe-v12-20261106/tok/bpe49152.json'
EOT_SRC, EOT_CL = 0, 100257
CHUNK = 1 << 25                                  # 32M source tokens per job


class W:
    src = enc = None


def setup():
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from tokenizers import Tokenizer
    import tiktoken
    W.src = Tokenizer.from_file(TOK)
    W.enc = tiktoken.get_encoding('cl100k_base')


def convert(job):
    """One chunk [lo, hi) of a source part; a document belongs to the chunk its leading EOT falls in."""
    path, out, lo, hi = job
    m = np.memmap(path, dtype=np.uint16, mode='r')
    end = len(m)
    if hi < end:                                   # extend to the next document start
        nxt = np.flatnonzero(m[hi:min(end, hi + (1 << 24))] == EOT_SRC)
        hi = hi + int(nxt[0]) if len(nxt) else end
    a = np.array(m[lo:hi])
    cuts = np.flatnonzero(a == EOT_SRC)
    spans = [(int(s) + 1, int(e)) for s, e in zip(cuts, list(cuts[1:]) + [len(a)]) if e > s + 1]
    pieces, n_in = [], 0
    for k in range(0, len(spans), 2048):
        batch = spans[k:k + 2048]
        texts = W.src.decode_batch([a[s:e].tolist() for s, e in batch])
        for ids in W.enc.encode_ordinary_batch(texts, num_threads=1):
            pieces.append(np.asarray([EOT_CL] + ids, dtype=np.uint32))
        n_in += sum(e - s for s, e in batch)
    arr = np.concatenate(pieces) if pieces else np.zeros(0, np.uint32)
    arr.tofile(out + '.tmp'); os.replace(out + '.tmp', out)
    return path, len(spans), int(n_in), int(len(arr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True); ap.add_argument('--mix', required=True)
    ap.add_argument('--total', type=float, required=True); ap.add_argument('--margin', type=float, default=1.3)
    ap.add_argument('--workers', type=int, default=48); ap.add_argument('--seed', type=int, default=14)
    a = ap.parse_args()
    mix = {k: float(v) for k, v in (x.split('=') for x in a.mix.split(','))}
    wsum = sum(mix.values()); report = {}
    with Pool(a.workers, initializer=setup) as pool:
        for dom, w in mix.items():
            files = sorted(glob.glob(f'{a.src}/{dom}/*.u16'))
            chunks = [(f, lo, min(lo + CHUNK, os.path.getsize(f) // 2)) for f in files for lo in range(0, os.path.getsize(f) // 2, CHUNK)]
            random.Random(f'{a.seed}-{dom}').shuffle(chunks)
            quota = w / wsum * a.total * a.margin
            os.makedirs(f'{a.dst}/{dom}', exist_ok=True)
            done = {os.path.basename(f)[:-4]: os.path.getsize(f) // 4 for f in glob.glob(f'{a.dst}/{dom}/*.u32')}
            have = sum(done.values()); jobs = []
            est = sum(os.path.getsize(f) // 2 for f in files) or 1
            for f, lo, hi in chunks:                    # shuffled 32M-token chunks until the source-token estimate covers the quota
                stem = f'{os.path.basename(f)[:-4]}_{lo // CHUNK:04d}'
                if stem in done:
                    continue
                if have >= quota:
                    break
                jobs.append((f, f'{a.dst}/{dom}/{stem}.u32', lo, hi)); have += hi - lo
            t0, docs, tin, tout = time.time(), 0, 0, 0
            for _, nd, ni, no in pool.imap_unordered(convert, jobs):
                docs += nd; tin += ni; tout += no
            total_out = sum(os.path.getsize(f) // 4 for f in glob.glob(f'{a.dst}/{dom}/*.u32'))
            report[dom] = dict(weight=w, quota=int(quota), files=len(jobs), source_tokens_all=int(est), docs=docs,
                               src_tokens=tin, cl_tokens=tout, cl_tokens_total=total_out, ratio=round(tout / max(1, tin), 3),
                               seconds=round(time.time() - t0))
            print('RETOK', dom, json.dumps(report[dom]), flush=True)
            json.dump(report, open(f'{a.dst}/retok_report.json', 'w'), indent=1)
    print('RETOK_DONE', flush=True)


if __name__ == '__main__':
    main()
