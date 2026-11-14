#!/usr/bin/env python3
"""In-process check of the serving engine (hf/serve_epode.py Engine) against EpodeForCausalLM.generate, no HTTP: one
request at a time and 4 together, greedy, ignore EOS, for engine variants (CUDA graph vs eager step, KV splits, side
stream, KV length). Prints the first differing token per prompt for each variant. usage: engine_debug.py <port dir> <ckpt>"""
import json, sys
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
qs = ['Question: ' + r['question'] + '\nAnswer:' for r in load_dataset('openai/gsm8k', 'main', split='test')][:4]
ids = [[0] + tok(q, add_special_tokens=False)['input_ids'] for q in qs]
N = 24
with torch.no_grad():
    ref = []
    for x in ids:
        t = torch.tensor([x], device='cuda')
        ref.append(model.generate(input_ids=t, attention_mask=torch.ones_like(t), max_new_tokens=N, do_sample=False, pad_token_id=0, eos_token_id=None)[0, len(x):].tolist())
    print('REF', [r[:6] for r in ref], flush=True)

    def run(eng, group):
        outs = {}
        reqs = [SE.Req(ids[i], N, True, lambda x: None) for i in group]
        eng.prefill(reqs)
        while eng.n:
            eng.decode()
        return [r.gen for r in reqs]

    def diff(g, r):
        return next((j for j, (u, v) in enumerate(zip(g, r)) if u != v), None)
    for name, kw in (('graph_L4352', dict()), ('eager_L4352', dict(eager=True)), ('graph_ns1', dict(ns=1)),
                     ('graph_nostream', dict(streams=False)), ('graph_L512', dict(max_len=512)), ('eager_L512_ns1', dict(max_len=512, ns=1, eager=True))):
        L = kw.pop('max_len', 4352)
        eng = SE.Engine(model, 4, L, 8192, **kw)
        solo = [run(eng, [i])[0] for i in range(4)]
        both = run(eng, [0, 1, 2, 3])
        print('VARIANT', name, json.dumps(dict(solo_first_diff=[diff(g, r) for g, r in zip(solo, ref)],
                                              batch4_first_diff=[diff(g, r) for g, r in zip(both, ref)], solo0=solo[0][:6])), flush=True)
        del eng; torch.cuda.empty_cache()
print('ENGINE_DEBUG_DONE', flush=True)
