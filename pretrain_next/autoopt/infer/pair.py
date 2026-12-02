"""autoopt paired A/B in ONE process: load the model once, switch configs by setting the model module's globals, alternate
A and B every round on every workload. CPU contention (launch-bound decode on a throttled cgroup) hits A and B alike, so the
per-round ratio B/A is far less noisy than comparing separate processes.

cfgs[0] = A (current best), cfgs[1] = B (candidate). Each cfg = {"env": {EPODE_*: v}, "force": {GLOBAL: v}}; env names map
to module globals (ENV2G). Output: per cfg numerics vs fp32 ref + greedy vs shipped; per workload the R ratios and median.
"""
import argparse, json, os, sys, time, statistics

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--cfgs', required=True)
ap.add_argument('--spec', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--workdir', required=True)
A = ap.parse_args()
cfgs, spec = json.loads(A.cfgs), json.load(open(A.spec))
ENV2G = {'EPODE_MOE_GROUPED': ('MOE_GROUPED', lambda v: v != '0'), 'EPODE_GQA_FOLD': ('GQA_FOLD', lambda v: v != '0'),
         'EPODE_MOE_DENSE_MAX': ('MOE_DENSE_MAX', int), 'EPODE_MOE_BMM_MAX': ('MOE_BMM_MAX', int),
         'EPODE_FP8': ('FP8', lambda v: v == '1'), 'EPODE_FUSED_ATTN': ('FUSED_ATTN', lambda v: v != '0'),
         'EPODE_DECODE_STREAMS': ('DECODE_STREAMS', lambda v: v != '0'), 'EPODE_MOE_TGROUPED': ('MOE_TGROUPED', lambda v: v != '0')}
# env every cfg shares is set before import (import-time behaviour identical); the rest is applied as globals
common = {k: v for k, v in cfgs[0].get('env', {}).items() if all(c.get('env', {}).get(k) == v for c in cfgs)}
for k, v in common.items():
    os.environ[k] = str(v)

import torch                                      # noqa: E402
from transformers import AutoModelForCausalLM     # noqa: E402

torch.set_num_threads(2)
res = dict(cfgs=cfgs, ok=False)
try:
    model = AutoModelForCausalLM.from_pretrained(A.model, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    mod = sys.modules[type(model).__module__]
    snap = {g: getattr(mod, g) for g, _ in ENV2G.values() if hasattr(mod, g)}
    snap.update({g: getattr(mod, g) for g in ('MOE_FUSED', 'FUSED_STEP', 'FUSED_PREFILL', 'FAST_GEN')})
    unknown = [k for c in cfgs for k in c.get('env', {}) if k not in ENV2G and k not in common]
    if unknown:
        raise RuntimeError(f'env switch not mappable to a global: {unknown}')

    def apply(c):
        for g, v in snap.items():
            setattr(mod, g, v)
        for k, v in c.get('env', {}).items():
            if k in ENV2G:
                g, conv = ENV2G[k]; setattr(mod, g, conv(str(v)))
        for g, v in c.get('force', {}).items():
            setattr(mod, g, v)

    V, dev = model.config.vocab_size, 'cuda'

    def ids(B, T, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(100, V, (B, T), generator=g).to(dev)

    def gen(x, n):
        return model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n,
                              do_sample=False, eos_token_id=None, pad_token_id=0)

    def timed(fn, it):
        ts = []
        for _ in range(it):
            torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    ref = torch.load(os.path.join(A.workdir, 'ref_logits.pt'))
    stok = torch.load(os.path.join(A.workdir, 'shipped_tokens.pt'))
    P, G = spec['probe'], spec['greedy']
    res['per_cfg'] = []
    with torch.no_grad():
        for c in cfgs:
            apply(c)
            xp = ids(P['B'], P['T'], 1234)
            lg = torch.cat([model(input_ids=xp[i:i + 2], logits_to_keep=P['keep']).logits.float() for i in range(0, xp.size(0), 2)])
            if not torch.isfinite(lg).all():
                raise RuntimeError('non-finite logits')
            r = ref.to(dev); d = (lg - r).abs()
            num = dict(max_abs=d.max().item(), mean_abs=d.mean().item(), top1=(lg.argmax(-1) == r.argmax(-1)).float().mean().item(),
                       kl=torch.nn.functional.kl_div(lg.log_softmax(-1), r.log_softmax(-1), log_target=True,
                                                     reduction='batchmean').item() / lg.size(1))
            del lg, r, d
            toks = gen(ids(G['B'], G['T'], 99), G['n'])[:, G['T']:].cpu()
            res['per_cfg'].append(dict(num=num, greedy_match=(toks == stok).float().mean().item()))

        jobs = []
        for w in spec['prefill']:
            x = ids(w['B'], w['T'], 7)
            jobs.append((f"prefill_b{w['B']}_t{w['T']}",
                         lambda x=x, w=w: w['B'] * w['T'] / timed(lambda: model(input_ids=x, logits_to_keep=1), spec.get('iters', 5))))
        for w in spec['decode']:
            x = ids(w['B'], w['T'], 8)

            def dj(x=x, n=w['n'], B=w['B']):
                t1 = timed(lambda: gen(x, 1), 3)
                tn = timed(lambda: gen(x, n + 1), 3)
                return B * n / max(tn - t1, 1e-6)
            jobs.append((f"decode_b{w['B']}", dj))
        for c in cfgs:                                   # warm-up: Triton compile, graph pools
            apply(c)
            for _, fn in jobs:
                fn()
        torch.cuda.reset_peak_memory_stats()
        R = spec.get('pair_rounds', 5)
        tput = {k: [[] for _ in cfgs] for k, _ in jobs}
        for rnd in range(R):
            order = list(range(len(cfgs))) if rnd % 2 == 0 else list(reversed(range(len(cfgs))))   # ABBA across rounds
            for k, fn in jobs:
                for i in order:
                    apply(cfgs[i]); tput[k][i].append(fn())
    res['tput'] = tput
    res['ratio'] = {k: [b / a for a, b in zip(v[0], v[1])] for k, v in tput.items()}
    res['ratio_med'] = {k: statistics.median(v) for k, v in res['ratio'].items()}
    res['perf'] = [{k: statistics.median(v[i]) for k, v in tput.items()} for i in range(len(cfgs))]
    res['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
    res['ok'] = True
except BaseException as e:   # noqa: BLE001
    res['error'] = f'{type(e).__name__}: {str(e)[:400]}'
json.dump(res, open(A.out, 'w'), indent=1)
