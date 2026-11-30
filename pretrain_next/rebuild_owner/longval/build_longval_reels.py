#!/usr/bin/env python3
"""Long-range lossless acceptance data (C vs final v3): uint16 tok17 reels per domain from /opt/fd1t/clean (read-only),
plus a disjoint held-out jsonl set (different source FILES) for KF_VAL_DIR. CPU only, run under taskset (<=4 cores).
Reel layout = kf12_reels: OUT/reels/<domain>/partNNNN.u16, each document led by EOT (0), part ends with EOT.
usage: build_longval_reels.py OUT"""
import glob, io, json, os, subprocess, sys
import numpy as np
from tokenizers import Tokenizer
OUT = sys.argv[1]
TOK = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
C = '/opt/fd1t/clean'
STEP_TOK = 1048576 * 2000
PLAN = {   # domain: (weight, [source dirs])
    'en': (0.45, ['en_ref/pes2o', 'en_ref/arxiv_papers', 'en_ref/doab', 'en_ref/gutenberg']),
    'code': (0.30, ['code/stackv2_edu']),
    'math': (0.15, ['math/nemotron_cc_math_4plus']),
    'zh': (0.10, ['zh/cci4_zh_high', 'zh/ultrafineweb_zh']),
}
def files(dirs):
    per = [sorted(glob.glob(f'{C}/{d}/*.jsonl.zst')) for d in dirs]
    val = [p[-1] for p in per if p]                       # last file of each source = held-out
    train, i = [], 0
    while any(per):                                       # round-robin over sources, excluding held-out files
        for p in per:
            if len(p) > 1 and i < len(p) - 1:
                train.append(p[i])
        i += 1
        if all(i >= len(p) - 1 for p in per): break
    return train, val
def docs(path):
    proc = subprocess.Popen(['zstd', '-dc', path], stdout=subprocess.PIPE)
    for line in io.TextIOWrapper(proc.stdout, encoding='utf-8', errors='replace'):
        try:
            t = json.loads(line); t = t if isinstance(t, str) else t.get('text', '')
        except Exception:
            continue
        if t: yield t
    proc.wait()
report = {}
os.makedirs(f'{OUT}/val', exist_ok=True)
for dom, (w, dirs) in PLAN.items():
    train, val = files(dirs)
    budget = int(STEP_TOK * w * 1.03)
    os.makedirs(f'{OUT}/reels/{dom}', exist_ok=True)
    n_tok, part, buf, buf_n, n_docs = 0, 0, [], 0, 0
    def flush():
        global part, buf, buf_n
        if buf:
            np.concatenate(buf + [np.zeros(1, np.uint16)]).tofile(f'{OUT}/reels/{dom}/part{part:04d}.u16'); part += 1
        buf, buf_n = [], 0
    for f in train:
        batch = []
        for t in docs(f):
            batch.append(t)
            if len(batch) == 2048:
                for e in TOK.encode_batch(batch, add_special_tokens=False):
                    a = np.asarray(e.ids, dtype=np.uint16); buf.append(np.zeros(1, np.uint16)); buf.append(a); buf_n += len(a) + 1; n_tok += len(a) + 1; n_docs += 1
                batch = []
                if buf_n > 400_000_000: flush()
                if n_tok >= budget: break
        if n_tok >= budget: break
    flush()
    vd = []
    for f in val:
        for t in docs(f):
            vd.append(t)
            if len(vd) >= 300 * (vd and 1): break
    with open(f'{OUT}/val/{dom}.jsonl', 'w') as fo:
        for t in vd[:300]: fo.write(json.dumps(t) + '\n')
    report[dom] = dict(weight=w, tokens=n_tok, docs=n_docs, parts=part, budget=budget, enough=n_tok >= budget,
                       train_files=[os.path.basename(x) for x in train[:50]], val_files=[os.path.relpath(x, C) for x in val])
    print(json.dumps({dom: {k: v for k, v in report[dom].items() if k != 'train_files'}}), flush=True)
json.dump(report, open(f'{OUT}/BUILD_REPORT.json', 'w'), indent=1)
print('BUILD_DONE')
