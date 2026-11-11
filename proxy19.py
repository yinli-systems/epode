#!/usr/bin/env python3
"""Proxy check of the v19 data on the 0.5B (Epode Note at the end of pretraining, bpe49152), in plain PyTorch on one GPU.

  mix     draw a v19 block from the bpe65536 reels (/opt/data19/out) by fixed shares, decode each chunk and re-encode
          it with the 0.5B's bpe49152 tokenizer -> one uint16 stream
  train   continue training from an HF folder on a mixture of streams ("ctl.u16=0.7,v19.u16=0.3"), equal tokens for
          every arm: AdamW, warmup then linear decay to 0, bf16 autocast, random windows; writes an HF folder (BF16)
Both arms differ only in --data, so the comparison is fair even though the optimizer is not the pretraining one.
usage: proxy19.py mix --out v19_49.u16 [--tokens 60000000]
       proxy19.py train --init note20000 --data a.u16=0.7,b.u16=0.3 --out DIR [--tokens 100e6 --batch 16 --seq 2048 --lr 1e-4]
"""
import argparse, glob, json, os, random, shutil, sys, time
import numpy as np

# v19b shares (2026-11-11 audit): tbr19, textbook19 and medtext19 are out (wrong worked answers, extraction damage, unit
# errors); the Wikipedia domains, PAQ and the GSM variants are the rebuilt, filtered versions; the model-written sets
# (mcq10, mathshort) keep a smaller share until their keys are checked.
SHARE = dict(wikilead19=.30, wikisimple19=.03, zhwiki19=.05, paq19=.04, mcq10_19=.10, mcq10cot_19=.04, gsmx19_native=.06, gsmx19_cot=.06,
             gsmmeta19=.05, mathshort19_minerva=.03, mathshort19_plain=.02, arith19=.03, exec19_out=.04, exec19_in=.03, exec19_py=.03)


def cmd_mix(a):
    from tokenizers import Tokenizer
    t65, t49 = Tokenizer.from_file(a.tok65), Tokenizer.from_file(a.tok49); rng = random.Random(1949); out = []; rep = {}
    have = {d: sorted(glob.glob(f'{a.root}/{d}/part_*.u16')) for d in SHARE}; tot = sum(w for d, w in SHARE.items() if have[d])
    for d, w in SHARE.items():
        if not have[d]: rep[d] = 'MISSING'; continue
        want = int(a.tokens * w / tot); got = 0; sizes = [os.path.getsize(f) for f in have[d]]
        while got < want:
            f = rng.choices(have[d], weights=sizes)[0]; m = np.memmap(f, dtype=np.uint16, mode='r')
            s = rng.randrange(max(1, len(m) - 40000)); z = np.flatnonzero(m[s:s + 100000] == 0)
            if not len(z): continue
            s += int(z[0]); e = min(len(m), s + 32768); z2 = np.flatnonzero(m[s + 1:e] == 0)
            if not len(z2): continue
            e = s + 1 + int(z2[-1]); seg = np.asarray(m[s:e]); cut = np.flatnonzero(seg == 0)
            docs = [seg[cut[i] + 1:(cut[i + 1] if i + 1 < len(cut) else len(seg))].tolist() for i in range(len(cut))]
            texts = t65.decode_batch([x for x in docs if x], skip_special_tokens=False)
            enc = [np.concatenate([[0], np.asarray(x.ids, dtype=np.uint32)]) for x in t49.encode_batch(texts, add_special_tokens=False)]
            if not enc: continue
            arr = np.concatenate(enc); assert arr.max() < 49152
            out.append(arr.astype(np.uint16)); got += len(arr)
        rep[d] = round(got / 1e6, 1)
    rng.shuffle(out); arr = np.concatenate(out + [np.zeros(1, np.uint16)]); arr.tofile(a.out)
    print('MIX19', len(arr), 'tokens (bpe49152)', rep, flush=True)


def cmd_train(a):
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors.torch import save_file
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    streams = [(np.memmap(p, dtype=np.uint16, mode='r'), float(w)) for p, w in (x.split('=') for x in a.data.split(','))]
    wsum = sum(w for _, w in streams); probs = [w / wsum for _, w in streams]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(a.init, trust_remote_code=True, dtype=torch.float32).to(dev).train()
    emb = [p for n, p in model.named_parameters() if n.startswith('emb.')]; rest = [p for n, p in model.named_parameters() if not n.startswith('emb.')]
    opt = torch.optim.AdamW([dict(params=rest, lr=a.lr), dict(params=emb, lr=a.lr * 0.2)], betas=(0.9, 0.95), weight_decay=0.0, fused=dev == 'cuda')
    steps = int(a.tokens // (a.batch * a.seq)); warm = min(100, steps // 10); t0 = time.time(); os.makedirs(a.out, exist_ok=True); log = open(f'{a.out}/log.jsonl', 'w')
    print(f'TRAIN19 {a.data} steps {steps} tokens/step {a.batch * a.seq}', flush=True)
    for step in range(steps):
        f = (step + 1) / warm if step < warm else max(0.0, (steps - step) / (steps - warm))
        for g, base in zip(opt.param_groups, (a.lr, a.lr * 0.2)): g['lr'] = base * f
        pick = rng.choice(len(streams), size=a.batch, p=probs)
        x = np.stack([np.asarray(streams[k][0][(o := int(rng.integers(0, len(streams[k][0]) - a.seq - 1))):o + a.seq]) for k in pick]).astype(np.int64)
        ids = torch.from_numpy(x).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == steps - 1:
            r = dict(step=step, loss=round(loss.item(), 4), gnorm=round(float(gn), 3), lr=round(a.lr * f, 7), tok_s=int((step + 1) * a.batch * a.seq / (time.time() - t0)))
            log.write(json.dumps(r) + '\n'); log.flush()
            if step % 200 == 0 or step == steps - 1: print('STEP19', json.dumps(r), flush=True)
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items()}
    ref = set(__import__('safetensors.torch', fromlist=['load_file']).load_file(f'{a.init}/model.safetensors').keys())
    save_file({k: v for k, v in sd.items() if k in ref}, f'{a.out}/model.safetensors', metadata=dict(format='pt'))
    for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'modeling_epode.py'): shutil.copy(f'{a.init}/{fn}', f'{a.out}/{fn}')
    print('TRAIN19_DONE', a.out, f'{(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['mix', 'train'])
    ap.add_argument('--out', required=True); ap.add_argument('--tokens', type=float, default=60e6); ap.add_argument('--root', default='/opt/data19/out')
    ap.add_argument('--tok65', default='/opt/剪辑小模型/step_9000/hf/tokenizer.json'); ap.add_argument('--tok49', default='/opt/data19/proxy/note20000/tokenizer.json')
    ap.add_argument('--init'); ap.add_argument('--data'); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--seed', type=int, default=19)
    a = ap.parse_args(); a.tokens = int(a.tokens)
    cmd_mix(a) if a.cmd == 'mix' else cmd_train(a)
