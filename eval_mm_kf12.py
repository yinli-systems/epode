#!/usr/bin/env python3
"""Image and audio evaluation for v12 checkpoints. Each multiple-choice task also runs with media shuffled across questions:
a score that does not drop means the model answers from the text alone.

usage: eval_mm_kf12.py --ckpt C --cfg F --tokenizer T --task mmmu|chartqa|mmau --out O [--n N]
"""
import argparse, ast, glob, io, json, re, string, time
import numpy as np, pyarrow.parquet as pq, soundfile as sf, torch
import torch.nn.functional as F
from PIL import Image
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend
from eval_kf12 import load
from mm_native import SR, LogMel, OwnAudioEncoder, audio_ntok, signal_mel_filters
from eval_chartqa import correct

DATA = '/opt/omni-tide-20261102/data'


class Runner:
    def __init__(s, a):
        backend.configure_performance(True); backend.enable_fa4()
        s.tok = KF.load_tokenizer(a.tokenizer)
        s.model, s.c = load(a.ckpt, a.cfg)
        sd = torch.load(a.ckpt, map_location='cpu', weights_only=False, mmap=True)
        s.vt = KF.NativeViT(s.c.d).cuda().eval(); s.vt.load_state_dict(sd['vproj'])
        s.at = OwnAudioEncoder(s.c.d).cuda().eval(); s.at.load_state_dict(sd['aproj'])
        s.at.packed_audio = sd.get('audio_attention') == 'valid_prefix_fa4'
        s.mel = LogMel(signal_mel_filters()).cuda()
        s.w = s.model.head.weight.bfloat16()

    def enc(s, text):
        return [t for t in s.tok.encode(text, add_special_tokens=False).ids if t > 2]

    def image(s, data, budget):
        return KF.patchify(Image.open(io.BytesIO(data)), budget)

    def row(s, question, images=(), audio=(), budget=KF.GENERAL_BUDGET):
        ids, pix, grids, wavs, ntok = [K.EOT], [], [], [], []
        for k, b in enumerate(images, 1):
            p, r, c = s.image(b, budget); ids += KF.image_prompt(s.enc, k, len(images), r * c); pix.append(p); grids.append((r, c))
        for k, x in enumerate(audio, 1):
            n = audio_ntok(len(x) / SR); ids += KF.audio_prompt(s.enc, k, len(audio), n); wavs.append(x); ntok.append(n)
        return dict(ids=ids + s.enc('\nQuestion: ' + question + '\nAnswer:'), pix=pix, grids=grids, wavs=wavs, ntok=ntok)

    @torch.no_grad()
    def logits(s, x, n, rows, arr):
        ar = torch.arange(len(rows), device='cuda')
        emb = s.model.emb; emb.visual = emb.audio = None
        pix = [p for r in rows for p in r['pix']]; grids = [g for r in rows for g in r['grids']]
        wavs = [w for r in rows for w in r['wavs']]; ntok = [t for r in rows for t in r['ntok']]
        if pix:
            emb.visual = s.vt(torch.from_numpy(np.concatenate(pix)).cuda(), torch.tensor(grids))
        if wavs:
            au = torch.from_numpy(np.concatenate(wavs)).float().cuda()
            emb.audio = s.at(s.mel(au, [len(w) for w in wavs], ntok), torch.tensor(ntok))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = s.model.hidden(x, backend.masks_from_cpu(arr, s.c))
        return F.linear(h[ar, n - 1].bfloat16(), s.w).float()

    def batch(s, rows, extra):
        L = -(-(max(len(r['ids']) for r in rows) + extra) // 128) * 128
        x = torch.full((len(rows), L), K.EOT, dtype=torch.long, device='cuda')
        for b, r in enumerate(rows):
            x[b, :len(r['ids'])] = torch.tensor(r['ids'], device='cuda')
        return x, torch.tensor([len(r['ids']) for r in rows], device='cuda')

    def view(s, x):
        arr = x.cpu().numpy().copy(); arr[arr == K.EOT] = 3; arr[:, 0] = K.EOT
        return arr

    def choose(s, rows, labels):
        x, n = s.batch(rows, 0)
        lg = s.logits(x, n, rows, s.view(x))
        return [max(ls, key=lambda l: lg[b, s.enc(' ' + l)[0]].item()) for b, ls in enumerate(labels)]

    def greedy(s, rows, max_new):
        x, n = s.batch(rows, max_new)
        start, ar = n.clone(), torch.arange(len(rows), device='cuda')
        for _ in range(max_new):
            lg = s.logits(x, n, rows, s.view(x)); lg[:, :3] = -1e9
            x[ar, n] = lg.argmax(-1); n = n + 1
        return [s.tok.decode(x[b, start[b]:n[b]].tolist(), skip_special_tokens=True).split('\n')[0].strip() for b in range(len(rows))]


def score_mc(R, samples, make, bs, out, name):
    perm = np.random.default_rng(20261106).permutation(len(samples)); shuf = {int(i): int(perm[(k + 1) % len(perm)]) for k, i in enumerate(perm)}
    res = {}
    for mode in ('matched', 'shuffled'):
        ok = 0
        for i in range(0, len(samples), bs):
            idx = list(range(i, min(i + bs, len(samples))))
            rows = [make(samples[j], samples[j if mode == 'matched' else shuf[j]]) for j in idx]
            got = R.choose(rows, [samples[j]['labels'] for j in idx])
            ok += sum(g == samples[j]['answer'] for g, j in zip(got, idx))
        res[mode] = round(100 * ok / len(samples), 2)
        print('PART', name, mode, res[mode], flush=True)
    res['n'] = len(samples); res['chance'] = round(100 * float(np.mean([1 / len(s['labels']) for s in samples])), 2)
    out[name] = res


def mmmu(R, a, out):
    samples = []
    for path in sorted(glob.glob(f'{DATA}/eval_mmmu/*/validation-*.parquet')):
        for r in pq.read_table(path).to_pylist():
            if r['question_type'] != 'multiple-choice':
                continue
            ch = ast.literal_eval(r['options']) if isinstance(r['options'], str) else r['options']
            labels = list(string.ascii_uppercase[:len(ch)])
            if r['answer'] not in labels:
                continue
            ims = [r[f'image_{i}']['bytes'] for i in range(1, 8) if r.get(f'image_{i}')]
            if ims:
                q = re.sub(r'<image\s+\d>', '[Image]', r['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in zip(labels, ch)))
                samples.append(dict(q=q, media=ims[:2], labels=labels, answer=r['answer']))
    score_mc(R, samples[:a.n], lambda s, m: R.row(s['q'], images=m['media']), 16, out, 'mmmu')


def mmau(R, a, out):
    samples = []
    for r in pq.read_table(f'{DATA}/eval_mmau_v051525/test_mini.parquet').to_pylist()[:a.n]:
        x, sr = sf.read(io.BytesIO(r['context']['bytes']), dtype='float32')
        x = x.mean(1) if x.ndim == 2 else x
        if sr != SR:
            import torchaudio.functional as AF
            x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
        ch = [re.sub(r'^\([A-Z]\)\s*', '', c) for c in r['choices']]
        answer = re.sub(r'^\([A-Z]\)\s*', '', r['answer'])
        labels = list(string.ascii_uppercase[:len(ch)])
        if answer in ch:
            samples.append(dict(q=r['instruction'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in zip(labels, ch)), media=[x[:30 * SR]], labels=labels, answer=labels[ch.index(answer)]))
    print('MMAU_ROWS', len(samples), flush=True)
    score_mc(R, samples, lambda s, m: R.row(s['q'], audio=m['media']), 16, out, 'mmau')


def chartqa(R, a, out):
    t = pq.read_table(glob.glob(f'{DATA}/eval_chartqa/data/test-*.parquet')[0]).to_pylist()[:a.n]
    ok = 0; shown = []
    for i in range(0, len(t), 16):
        part = t[i:i + 16]
        pics = [t[(i + k + 1) % len(t) if a.shuffle else i + k]['image']['bytes'] for k in range(len(part))]
        rows = [R.row(r['query'], images=[p], budget=KF.DENSE_BUDGET) for r, p in zip(part, pics)]
        for r, p in zip(part, R.greedy(rows, 16)):
            golds = r['label'] if isinstance(r['label'], list) else [r['label']]
            good = any(correct(g, p) for g in golds); ok += good
            if len(shown) < 8:
                shown.append(dict(q=r['query'][:70], gold=golds[0], pred=p[:50]))
    out['chartqa'] = dict(relaxed=round(100 * ok / len(t), 2), n=len(t), samples=shown)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('ckpt', 'cfg', 'tokenizer', 'task', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--shuffle', action='store_true')
    a = ap.parse_args(); t0 = time.time(); out = {}
    R = Runner(a)
    with K.Shadow(R.model).on():
        dict(mmmu=mmmu, mmau=mmau, chartqa=chartqa)[a.task](R, a, out)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('MM_EVAL', json.dumps(out, ensure_ascii=False), flush=True)
