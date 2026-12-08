#!/usr/bin/env python3
"""Score the Keyframe E06 3.3B MoE (cl100k tokenizer, untied head) with exactly the v13 protocol of eval_kf12.py.

eval_kf12 imports kf12_model, which rewrites K.EOT to 0 and replaces backend.masks_from_cpu for our 49152 tokenizer.
This wrapper keeps the originals, imports eval_kf12 for its item sets, prompts and scoring, then restores EOT 100257
and the original masking, loads E06 with its own load_model and encodes with tiktoken cl100k_base. Generation uses the KV-cache decoder
by default (KF_E06_DECODER=recompute for the old recomputation decoder).
usage: eval_e06.py --ckpt final.pt --out OUT.json [--tasks mc,bpb,gsm8k,mbpp,humaneval_raw,humaneval_rstrip]
"""
import argparse, json, time
import keyframe_extreme_backend as backend
ORIG_MASKS = backend.masks_from_cpu
import keyframe_train_take5_v4 as K
ORIG_EOT = K.EOT
import eval_kf12 as E          # rewrites K.EOT and backend.masks_from_cpu as a side effect
K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
# decoder: 'kv' (kf12_infer.generate_kv, KV cache: 2.5x faster on HumanEval, 6.9x on GSM8K, 16/16 HumanEval and 25/32 GSM8K
# outputs identical to recomputation; the rest differ only where BF16 rounding flips a near-tie) or 'recompute'.
# Default kv since step 1500 of e06mid16x2; the baseline, step 500 and step 1000 used recompute and are re-scored with kv later.
import os
DECODER = os.environ.get('KF_E06_DECODER', 'kv')
if DECODER == 'recompute':
    E.generate = E.generate_recompute
from keyframe_extreme_bench import load_model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mc', type=int, default=100000); ap.add_argument('--docs', type=int, default=300); ap.add_argument('--gsm', type=int, default=400)
    ap.add_argument('--mbpp', type=int, default=200); ap.add_argument('--humaneval', type=int, default=164)
    ap.add_argument('--tasks', default='mc,bpb,gsm8k,mbpp,humaneval_raw,humaneval_rstrip')
    a = ap.parse_args()
    t0 = time.time()
    backend.configure_performance(True); backend.enable_fa4()
    import tiktoken
    tok = tiktoken.get_encoding('cl100k_base')
    enc = lambda s: tok.encode(s, disallowed_special=())
    decode = lambda ids: tok.decode([i for i in ids if i < tok.n_vocab])
    model, c, meta = load_model(a.ckpt, E.SEQ)
    model.eval()
    assert K.EOT == 100257 and backend.masks_from_cpu is ORIG_MASKS
    tasks = a.tasks.split(',')
    res = dict(ckpt=a.ckpt, model='keyframe-e06-3.3b-moe', protocol='v13', decoder=DECODER)
    with K.Shadow(model).on():
        if 'mc' in tasks:
            res['mc'] = E.eval_mc(model, c, enc, a.mc)
        if 'bpb' in tasks:
            res['bpb'] = E.eval_bpb(model, c, enc, '/opt/keyframe-v12-20261106/tok/heldout', a.docs)
        for name, fn, n in (('gsm8k', E.eval_gsm, a.gsm), ('mbpp', E.eval_mbpp, a.mbpp),
                            ('humaneval_raw', lambda *x: E.eval_humaneval(*x, strip=False), a.humaneval),
                            ('humaneval_rstrip', lambda *x: E.eval_humaneval(*x, strip=True), a.humaneval)):
            if name in tasks:
                res[name] = fn(model, c, enc, decode, n)
                print('PART', name, res[name], flush=True)
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('EVAL', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
