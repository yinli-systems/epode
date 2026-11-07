#!/usr/bin/env python3
"""Sample whole documents from reels (decoded back to text) for quality checks, and score English ones with the
FineWeb-Edu classifier (0-5 educational value; the FineWeb-Edu dataset keeps >= 3).

usage: sample14.py sample --reels R --out DIR dom=n [dom=n ...]
       sample14.py score  --dir DIR dom [dom ...]      (writes DIR/scores.json)
"""
import argparse, glob, json, os, random, sys
import numpy as np

TOK = '/opt/keyframe-v12-20261106/tok/bpe49152.json'


def sample(reels, out, specs):
    from tokenizers import Tokenizer
    tok, rng = Tokenizer.from_file(TOK), random.Random(11)
    os.makedirs(out, exist_ok=True)
    for spec in specs:
        dom, n = spec.split('='); n = int(n)
        files = sorted(glob.glob(f'{reels}/{dom}/*.u16')); rng.shuffle(files)
        docs = []
        for f in files[:max(1, min(len(files), n // 4 + 1))]:
            a = np.memmap(f, dtype=np.uint16, mode='r')
            cuts = list(np.flatnonzero(a == 0)) + [len(a)]
            k = min(len(cuts) - 1, max(1, n // max(1, min(len(files), n // 4 + 1)) + 1))
            for i in rng.sample(range(len(cuts) - 1), k):
                docs.append(a[cuts[i] + 1:cuts[i + 1]].tolist())
        rng.shuffle(docs)
        texts = tok.decode_batch(docs[:n])
        with open(f'{out}/{dom}.jsonl', 'w') as fh:
            for t in texts:
                fh.write(json.dumps(dict(text=t[:6000]), ensure_ascii=False) + '\n')
        print('SAMPLED', dom, len(texts), flush=True)


def score(d, doms):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.backends.cuda.enable_cudnn_sdp(False)   # cuDNN has no engine for this attention on B300
    name = 'HuggingFaceFW/fineweb-edu-classifier'
    tk = AutoTokenizer.from_pretrained(name, token=False)
    m = AutoModelForSequenceClassification.from_pretrained(name, token=False, torch_dtype=torch.bfloat16).cuda().eval()
    res = {}
    for dom in doms:
        texts = [json.loads(l)['text'] for l in open(f'{d}/{dom}.jsonl')]
        s = []
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                x = tk(texts[i:i + 64], return_tensors='pt', padding='longest', truncation=True, max_length=512).to('cuda')
                s += m(**x).logits.squeeze(-1).float().clamp(0, 5).tolist()
        s = np.array(s)
        res[dom] = dict(n=len(s), mean=round(float(s.mean()), 3), below_2=round(float((s < 2).mean() * 100), 1),
                        below_2_5=round(float((s < 2.5).mean() * 100), 1), at_least_3=round(float((s >= 3).mean() * 100), 1))
        print('SCORE', dom, json.dumps(res[dom]), flush=True)
    json.dump(res, open(f'{d}/scores.json', 'w'), indent=1)


if __name__ == '__main__':
    mode = sys.argv[1]
    ap = argparse.ArgumentParser()
    if mode == 'sample':
        ap.add_argument('--reels'); ap.add_argument('--out'); ap.add_argument('specs', nargs='+')
        a = ap.parse_args(sys.argv[2:]); sample(a.reels, a.out, a.specs)
    else:
        ap.add_argument('--dir'); ap.add_argument('doms', nargs='+')
        a = ap.parse_args(sys.argv[2:]); score(a.dir, a.doms)
