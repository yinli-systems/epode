"""Pretraining-style replay text for SFT (keeps base skills): DCLM-baseline 45%, FineWeb-Edu 40%, Chinese FineWeb-Edu 15%
(by documents of 400-20,000 characters), decontaminated with decon_chat's 13-gram index, tokenized for one model into a
uint32 stream where every document starts with EOT.
usage: build_replay.py KIND OUT.u32 [--tokens 60000000]"""
import glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq, numpy as np
import chat_format as CF
kind, out = sys.argv[1:3]; target = int(sys.argv[sys.argv.index('--tokens') + 1]) if '--tokens' in sys.argv else 60_000_000
RAW = '/opt/chat17/data/raw/replay'
def docs(pat, col='text'):
    for f in sorted(glob.glob(pat, recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=[col]):
            for t in b.column(0).to_pylist():
                if t and 400 <= len(t) <= 20000: yield t
from multiprocessing import Pool
import decon_chat
def enc_one(t):
    if decon_chat.hit(t): return None
    return [CF.EOT_ID[KIND]] + ENC(t)
def init():
    global ENC, KIND; KIND = kind; ENC = CF.encoder(kind); decon_chat._load()
src = [('dclm', f'{RAW}/dclm/**/*.parquet', .45), ('fwedu', f'{RAW}/fineweb-edu/**/*.parquet', .40), ('zh', f'{RAW}/zh/**/*.parquet', .15)]
arr, stats = [], {}
decon_chat._load()                     # loaded once before the fork: workers share it copy-on-write
with Pool(int(os.environ.get("CHAT17_WORKERS", "48")), initializer=init) as p:
    for name, pat, share in src:
        need, got, nd, nx = int(target * share), 0, 0, 0
        for ids in p.imap(enc_one, docs(pat), chunksize=64):
            if ids is None: nx += 1; continue
            arr.append(np.asarray(ids, dtype=np.uint32)); got += len(ids); nd += 1
            if got >= need: break
        stats[name] = dict(docs=nd, tokens=got, decon_removed=nx); print('REPLAY', name, json.dumps(stats[name]), flush=True)
rng = random.Random(1234); rng.shuffle(arr)
np.concatenate(arr).tofile(out)
json.dump(dict(kind=kind, stats=stats, tokens=int(sum(len(a) for a in arr))), open(out + '.json', 'w'), indent=1)
print('REPLAY_DONE', out, sum(len(a) for a in arr), flush=True)
