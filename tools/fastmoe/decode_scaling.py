#!/usr/bin/env python3
"""Greedy decode throughput of one port at several batch sizes (same random tokens as bench_speed.py: prompt 256, 128 new
tokens, no stop), for the engines selected by the module flags: 'fused' (Triton decoder, CUDA graph), 'graph' (torch
decode step, CUDA graph, dense experts), 'hf' (transformers generate). Smoke test first: fused vs graph on 2 prompts.
usage: decode_scaling.py <port dir> <ckpt.f16.pt> <out.json> [batches...]"""
import json, sys, time
import torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
batches = [int(b) for b in sys.argv[4:]] or [1, 4, 16, 32, 64, 128, 256]
g = torch.Generator().manual_seed(0)
ids = lambda b, n: torch.randint(1000, 31999, (b, n), generator=g).cuda()
ENG = dict(fused=dict(MOE_FUSED=True, FUSED_STEP=True, FAST_GEN=True), graph=dict(MOE_FUSED=False, FUSED_STEP=False, FAST_GEN=True),
           hf=dict(MOE_FUSED=True, FUSED_STEP=False, FAST_GEN=False), hf_old=dict(MOE_FUSED=False, FUSED_STEP=False, FAST_GEN=False))
def use(e):
    for k, v in ENG[e].items(): setattr(ME, k, v)
def gen(x, n):
    return model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0, eos_token_id=None)
with torch.no_grad():
    x = ids(2, 64); outs = {}
    for e in ('graph', 'fused'):
        use(e); outs[e] = gen(x, 24)[:, 64:]
    print('SMOKE identical rows %d of 2, first 12 tokens graph %s fused %s' % (int((outs['graph'] == outs['fused']).all(-1).sum()),
          outs['graph'][0, :12].tolist(), outs['fused'][0, :12].tolist()), flush=True)
    res = []
    for b in batches:
        x = ids(b, 256)
        for e in ('fused', 'graph', 'hf'):
            if e != 'fused' and b > 64: continue
            use(e); gen(x[:, :32], 8); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
            y = gen(x, 128); torch.cuda.synchronize(); dt = time.time() - t
            r = dict(engine=e, batch=b, new=y.shape[1] - 256, tok_s=round(b * (y.shape[1] - 256) / dt, 1), ms_step=round(1000 * dt / 128, 2),
                     peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
            res.append(r); print('SCALING', json.dumps(r), flush=True)
json.dump(res, open(sys.argv[3], 'w'), indent=1); print('SCALING_DONE', flush=True)
