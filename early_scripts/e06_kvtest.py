#!/usr/bin/env python3
"""Can E06's eval use the KV-cache decoder (kf12_infer.generate_kv) instead of recomputation?
Greedy decoding must give the same text, so this runs the same GSM8K and HumanEval prompts through both decoders,
reports the fraction of identical outputs and the speedup.
usage: e06_kvtest.py --ckpt step.pt [--gsm 32] [--he 16]
"""
import argparse, json, time
import keyframe_extreme_backend as backend
ORIG_MASKS = backend.masks_from_cpu
import keyframe_train_take5_v4 as K
ORIG_EOT = K.EOT
import eval_kf12 as E
K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
from keyframe_extreme_bench import load_model
import torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True)
    ap.add_argument('--gsm', type=int, default=32); ap.add_argument('--he', type=int, default=16)
    a = ap.parse_args()
    backend.configure_performance(True); backend.enable_fa4()
    import tiktoken
    tok = tiktoken.get_encoding('cl100k_base')
    enc = lambda s: tok.encode(s, disallowed_special=())
    decode = lambda ids: tok.decode([i for i in ids if i < tok.n_vocab])
    model, c, meta = load_model(a.ckpt, E.SEQ); model.eval()
    assert K.EOT == 100257
    from kf12_infer import generate_kv
    t = json.load(open(E.GEN))['gsm8k']; pre = enc(t['prefix'])
    jobs = [('gsm8k', [[K.EOT] + pre + enc(i['q']) for i in t['items'][:a.gsm]], min(t['max_new'], 256), t['stop']),
            ('humaneval', [[K.EOT] + enc(i['prompt']) for i in json.load(open(E.CODE))['humaneval'][:a.he]], 384, '\ndef ')]
    rep = {}
    with K.Shadow(model).on():
        for name, prompts, max_new, stop in jobs:
            torch.cuda.synchronize(); t0 = time.time()
            ref = E.generate_recompute(model, c, enc, prompts, max_new, stop, decode)
            torch.cuda.synchronize(); t1 = time.time()
            try:
                kv = generate_kv(model, c, enc, prompts, max_new, stop, decode)
                err = None
            except Exception as e:
                kv, err = [None] * len(prompts), f'{type(e).__name__}: {str(e)[:300]}'
            torch.cuda.synchronize(); t2 = time.time()
            same = sum(1 for r, k in zip(ref, kv) if k is not None and r.strip() == k.strip())
            prefix = sum(1 for r, k in zip(ref, kv) if k is not None and (r.strip()[:200] == k.strip()[:200]))
            rep[name] = dict(n=len(prompts), identical=same, same_first_200_chars=prefix, recompute_s=round(t1 - t0, 1),
                             kv_s=round(t2 - t1, 1), speedup=round((t1 - t0) / max(1e-6, t2 - t1), 1), error=err)
            print('KVTEST', name, json.dumps(rep[name]), flush=True)
            if err is None and same < len(prompts):
                for r, k in zip(ref, kv):
                    if r.strip() != k.strip():
                        print('  DIFF ref:', repr(r[:160])); print('       kv :', repr(k[:160])); break
    print('KVTEST_DONE', flush=True)


if __name__ == '__main__':
    main()
