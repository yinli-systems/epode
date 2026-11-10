"""Same documents in two tokenizations, for the tokenizer A/B: from every domain of the 7B stable mix, documents worth
its mix share of TOTAL bytes are copied as bpe49152 ids (unchanged) and re-encoded with bpe65536_r1. Output reels:
<out>/sub49/<dom>/part.u16 and <out>/sub65/<dom>/part.u16, documents separated by id 0 (<|eot|> in both).
usage: tok_sub17.py <mix.env> <out> [total_GB]"""
import glob, os, random, re, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels', '/opt/keyframe-v12-20261106/reels']
T49, T65 = '/opt/keyframe-v12-20261106/tok/bpe49152.json', '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'


def work(args):
    name, want, out = args
    from tokenizers import Tokenizer
    t49, t65 = Tokenizer.from_file(T49), Tokenizer.from_file(T65)
    files = next((sorted(glob.glob(f'{r}/{name}/*.u16')) for r in ROOTS if glob.glob(f'{r}/{name}/*.u16')), [])
    rng = random.Random(name); rng.shuffle(files)
    a49, a65, got = [], [], 0
    for f in files * 4:
        a = np.memmap(f, dtype=np.uint16, mode='r')
        if a.size < 64: continue
        st = rng.randrange(0, max(1, a.size - 8_000_000)); ch = np.asarray(a[st:st + 8_000_000]).astype(np.int64)
        cut = np.flatnonzero(ch == 0)
        docs = [ch[cut[i] + 1:cut[i + 1]] for i in range(len(cut) - 1) if cut[i + 1] - cut[i] > 16]
        texts = t49.decode_batch([d.tolist() for d in docs], skip_special_tokens=False)
        enc = t65.encode_batch(texts, add_special_tokens=False)
        for d, tx, e in zip(docs, texts, enc):
            a49.append(np.concatenate([[0], d])); a65.append(np.concatenate([[0], np.asarray(e.ids)]))
            got += len(tx.encode())
            if got >= want: break
        if got >= want: break
    for tag, arrs in (('sub49', a49), ('sub65', a65)):
        os.makedirs(f'{out}/{tag}/{name}', exist_ok=True)
        np.concatenate(arrs + [np.zeros(1, np.int64)]).astype(np.uint16).tofile(f'{out}/{tag}/{name}/part.u16')
    n49 = sum(len(x) for x in a49); n65 = sum(len(x) for x in a65)
    return name, got, n49, n65


if __name__ == '__main__':
    env, out = sys.argv[1], sys.argv[2]; total = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    spec = re.search(r'KF_MIX="([^"]+)"', open(env).read().replace('\\\n', '')).group(1)
    w = {i.split('=')[0]: float(i.split('=')[1]) for i in spec.split(',')}; s = sum(w.values())
    jobs = [(n, max(4e6, v / s * total * 1e9), out) for n, v in w.items()]
    tb = t49 = t65 = 0
    with ProcessPoolExecutor(8) as ex:
        for name, got, n49, n65 in ex.map(work, jobs):
            tb += got; t49 += n49; t65 += n65
            print(f'SUB {name:18s} {got/1e6:8.1f} MB  49K {n49/1e6:7.1f}M tok  65K {n65/1e6:7.1f}M tok  ratio {n49/max(1,n65):.3f}', flush=True)
    print(f'SUB_DONE bytes {tb/1e9:.2f} GB  tokens49 {t49/1e9:.3f} B  tokens65 {t65/1e9:.3f} B  bytes/token 49K {tb/t49:.3f} 65K {tb/t65:.3f}')

