#!/usr/bin/env python3
"""Serving engine after the server start-up warm-up prefills, run as in the server: Engine.run in a background thread, requests submitted from the main thread
(8 solo, then 32 at once with different max_tokens, like serve_check.py), against generate(). Variants: graphs captured
in the main thread (as serve_epode.py does) vs Engine built inside the engine thread.
usage: engine_debug2.py <port dir> <ckpt>"""
import json, sys, threading
import torch
P = sys.argv[1]; sys.path.insert(0, P); import modeling_epode as ME  # noqa: F401
import serve_epode as SE
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
qs = ['Question: ' + r['question'] + '\nAnswer:' for r in load_dataset('openai/gsm8k', 'main', split='test')][:32]
ids = [[0] + tok(q, add_special_tokens=False)['input_ids'] for q in qs]
N = 64
with torch.no_grad():
    ref = []
    for x in ids:
        t = torch.tensor([x], device='cuda')
        ref.append(model.generate(input_ids=t, attention_mask=torch.ones_like(t), max_new_tokens=N, do_sample=False, pad_token_id=0, eos_token_id=None)[0, len(x):].tolist())
diff = lambda g, r: next((j for j, (u, v) in enumerate(zip(g, r)) if u != v), None)

def ask(eng, items):
    done, outs = [threading.Event() for _ in items], [[] for _ in items]
    def mk(i):
        def emit(x):
            if x is None: done[i].set()
            elif x[0] is not None: outs[i].append(x[0])
        return emit
    for i, (x, n) in enumerate(items):
        eng.submit(SE.Req(x, n, True, mk(i)))
    for d in done: d.wait(120)
    return outs

with torch.no_grad():                                           # the server's start-up warm-up (serve_epode.build_model)
    for b, n in ((1, 32), (1, 513), (4, 513), (8, 513), (1, 3585), (8, 3585)):
        model(input_ids=torch.randint(1000, 30000, (b, n), device='cuda'), use_cache=True, logits_to_keep=1)
for name in ('warmup_thread_main_capture',):
    holder = {}
    if name.endswith('thread_main_capture'):
        eng = SE.Engine(model, 64, 4352, 8192); threading.Thread(target=eng.run, daemon=True).start()
    else:
        ready = threading.Event()
        def body():
            holder['e'] = SE.Engine(model, 64, 4352, 8192); ready.set(); holder['e'].run()
        threading.Thread(target=body, daemon=True).start(); ready.wait(); eng = holder['e']
    solo = [ask(eng, [(ids[i], N)])[0] for i in range(8)]
    conc = ask(eng, [(ids[i], N - 3 * (i % 5)) for i in range(32)])
    print('VARIANT2', name, json.dumps(dict(solo_first_diff=[diff(g, r) for g, r in zip(solo, ref)],
                                           conc_first_diff=[diff(g, r) for g, r in zip(conc, ref)], solo0=solo[0][:6], ref0=ref[0][:6])), flush=True)
print('ENGINE_DEBUG3_DONE', flush=True)
