#!/usr/bin/env python3
"""MixedStep (hf/serve_epode.py, round 3d: prefill fused with the decode step) against the engine's separate decode step +
eager prefill, on real text (GSM8K train). Scenario: B requests admitted and decoded 4 steps, then one iteration that
admits a new prompt (old path: decode() then prefill(); new path: mixed()), then 24 more decode steps; every request's
tokens are compared. Positive control: the old path twice must be identical. Then the wall time of that one iteration
(host + GPU: what every running request waits for) for B in 1..63 and prompt lengths 128 / 512 / 2048.
usage: mixed_check.py <port dir> <ckpt.f16.pt>"""
import json, statistics, sys, time
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME   # noqa: F401
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17, serve_epode as SE
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
ds = load_dataset('openai/gsm8k', 'main', split='train')
TOK = tok('\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(400))), add_special_tokens=False)['input_ids']
m = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
E = SE.Engine(m, 64, 4352, 8192, chunk=8192, mixed=True)


def prompt(i, n):
    return [0] + TOK[1000 + 97 * i: 1000 + 97 * i + n - 1]


def sync():
    torch.cuda.synchronize()


def scenario(B, T, mixed, after=24):
    reqs = [SE.Req(prompt(i, 120 + 37 * i), 10 ** 6, True, lambda x: None) for i in range(B)]
    with torch.no_grad():
        for i in range(0, B, 8):
            E.prefill(reqs[i:i + 8])
        for _ in range(4):
            E.decode()
        new = SE.Req(prompt(500, T), 10 ** 6, True, lambda x: None)
        sync(); t = time.perf_counter()
        if mixed:
            E.mixed([new])
        else:
            E.decode(); E.prefill([new])
        sync(); ms = 1000 * (time.perf_counter() - t)
        for _ in range(after):
            E.decode()
    gens = [list(r.gen) for r in reqs + [new]]
    E.free(list(range(E.n)))
    return gens, ms


def firstdiv(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)


out = {}
for B, T in ((1, 64), (8, 512), (31, 300), (63, 1000)):
    ga, _ = scenario(B, T, False)
    ga2, _ = scenario(B, T, False)
    gm, _ = scenario(B, T, True)
    d = [firstdiv(x, y) for x, y in zip(gm, ga)]
    out[(B, T)] = dict(control_identical=ga == ga2, mixed_identical=sum(x is None for x in d), n=len(d),
                       first_divergence=[x for x in d if x is not None][:10], new_prompt_divergence=d[-1])
    print('MIXED_PARITY B=%d T=%d %s' % (B, T, json.dumps(out[(B, T)])), flush=True)

for T in (128, 512, 2048):
    for B in (1, 8, 16, 32, 63):
        to = [scenario(B, T, False, 0)[1] for _ in range(4)][1:]
        tm = [scenario(B, T, True, 0)[1] for _ in range(4)][1:]
        print('MIXED_MS T=%d B=%d old %.2f mixed %.2f' % (T, B, statistics.median(to), statistics.median(tm)), flush=True)
ok = all(v['control_identical'] for v in out.values())
print('MIXED_CHECK_DONE control_ok %s' % ok, flush=True)
