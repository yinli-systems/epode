#!/usr/bin/env python3
"""Expert-GEMM choice for the mixed step (round 3d): wall time of one MixedStep iteration (B = 16 decode rows + one prompt
of T tokens, real text) with the routed experts of decode (_moe_routed) or the Triton grouped GEMMs at several tiles, for
T = 256 / 512 / 1024; then a kernel-category profile of the T = 512 iteration with the default choice. Output of each
choice against the routed one: max |delta| of the new prompt's first token logits is not available here, so equality of
the tokens of all 17 rows after the step is reported instead.
usage: mixed_sweep.py <port dir> <ckpt.f16.pt>"""
import collections, json, statistics, sys, time
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17, serve_epode as SE
from torch.profiler import profile, ProfilerActivity
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
ds = load_dataset('openai/gsm8k', 'main', split='train')
TOK = tok('\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(400))), add_special_tokens=False)['input_ids']
m = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
E = SE.Engine(m, 64, 4352, 8192, chunk=8192, mixed=True)
prompt = lambda i, n: [0] + TOK[1000 + 97 * i: 1000 + 97 * i + n - 1]


def step(B, T, prof=False):
    reqs = [SE.Req(prompt(i, 120 + 37 * i), 10 ** 6, True, lambda x: None) for i in range(B)]
    with torch.no_grad():
        for i in range(0, B, 8):
            E.prefill(reqs[i:i + 8])
        for _ in range(3):
            E.decode()
        new = SE.Req(prompt(500, T), 10 ** 6, True, lambda x: None)
        torch.cuda.synchronize(); t = time.perf_counter()
        if prof:
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                E.mixed([new]); torch.cuda.synchronize()
        else:
            E.mixed([new]); torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t)
    toks = [r.gen[-1] for r in reqs + [new]]
    E.free(list(range(E.n)))
    return ms, toks, (p if prof else None)


CFGS = {'routed': None, 'grp_default': {}, 'grp_BM32_N128_K64_w4s3': dict(BM=32, BNU=128, BND=128, BK=64, WU=4, WD=4, SU=3, SD=3),
        'grp_BM32_N64_K64_w4s4': dict(BM=32, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=4, SD=4),
        'grp_BM64_N64_K64_w4s3': dict(BM=64, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=3, SD=3),
        'grp_BM16_N64_K64_w4s4': dict(BM=16, BNU=64, BND=64, BK=64, WU=4, WD=4, SU=4, SD=4),
        'grp_BM32_N128_K128_w8s3': dict(BM=32, BNU=128, BND=128, BK=128, WU=8, WD=8, SU=3, SD=3)}
base = dict(ME.TGROUPED_CFG)
for T in (256, 512, 1024):
    ref = None
    for name, cfg in CFGS.items():
        SE.ROUTED_MAX = 10 ** 9 if cfg is None else 0
        ME.TGROUPED_CFG.clear(); ME.TGROUPED_CFG.update(base); ME.TGROUPED_CFG.update(cfg or {})
        try:
            runs = [step(16, T) for _ in range(5)]
        except Exception as e:
            print('SWEEP T=%d %s error %s' % (T, name, type(e).__name__), flush=True); continue
        ms = statistics.median(r[0] for r in runs[1:]); toks = runs[-1][1]
        ref = ref or toks
        print('SWEEP T=%d B=16 %s ms %.2f tokens_equal_routed %d/%d' % (T, name, ms, sum(a == b for a, b in zip(toks, ref)), len(ref)), flush=True)
SE.ROUTED_MAX = 1024; ME.TGROUPED_CFG.clear(); ME.TGROUPED_CFG.update(base)
step(16, 512)
ms, _, p = step(16, 512, prof=True)
tot = collections.Counter(); cnt = collections.Counter()
for e in p.key_averages():
    k = e.key
    g = next((c for c in ('_k_moe_up', '_k_moe_down', '_k_flash', '_k_attn', '_k_prep', '_k_rms', '_k_combine', '_k_route', '_k_align', '_k_silu', 'gemm', 'nvjet', 'cutlass', 'Memcpy', 'Memset', 'index', 'elementwise') if c.lower() in k.lower()), 'other')
    tot[g] += e.self_device_time_total / 1000; cnt[g] += e.count
print('MIXPROF T=512 B=16 wall %.2f gpu %.2f %s' % (ms, sum(tot.values()), json.dumps({k: [round(v, 2), cnt[k]] for k, v in tot.most_common()})), flush=True)
print('SWEEP_DONE', flush=True)
