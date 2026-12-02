"""autoopt inference trial: one config of one Epode MoE model on one GPU, in its own process (env switches are read at import).

Measures prefill tok/s, greedy-decode tok/s, peak memory; numerics vs an fp32 reference (logits) and greedy tokens vs the
shipped config; optional torch.profiler attribution. Writes one JSON.
Config = {"env": {EPODE_*: ...}, "force": {module_global: value}, "dtype": "bf16"|"fp32", "ref": bool}.
"force" sets module globals AFTER model init (init may switch paths off, e.g. _torch_paths_only for non-power-of-two widths).
"""
import argparse, json, os, sys, time, statistics

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--cfg', required=True)
ap.add_argument('--spec', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--workdir', required=True)      # ref_logits.pt / shipped_tokens.pt live here
ap.add_argument('--profile', action='store_true')
A = ap.parse_args()
cfg, spec = json.loads(A.cfg), json.load(open(A.spec))
for k, v in cfg.get('env', {}).items():
    os.environ[k] = str(v)

import torch                                      # noqa: E402
from transformers import AutoModelForCausalLM     # noqa: E402

torch.set_num_threads(2)
res = dict(cfg=cfg, ok=False)


def dump():
    json.dump(res, open(A.out, 'w'), indent=1)


try:
    dt = torch.float32 if cfg.get('dtype') == 'fp32' else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(A.model, trust_remote_code=True, dtype=dt).cuda().eval()
    mod = sys.modules[type(model).__module__]
    for k, v in cfg.get('force', {}).items():
        setattr(mod, k, v)
    res['paths'] = {k: getattr(mod, k, None) for k in ('MOE_FUSED', 'FUSED_STEP', 'FUSED_PREFILL', 'FAST_GEN', 'MOE_GROUPED',
                                                       'GQA_FOLD', 'MOE_DENSE_MAX', 'MOE_BMM_MAX', 'FP8')}
    V = model.config.vocab_size
    dev = 'cuda'

    def ids(B, T, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(100, V, (B, T), generator=g).to(dev)

    # ---- numerics probe: logits of the last NP positions, fixed random prompts ----
    P = spec['probe']
    x = ids(P['B'], P['T'], 1234)
    with torch.no_grad():
        # chunks of 2 sequences, only the kept positions' logits (Canto fp32 + full 100K-vocab logits overflow a 24 GB slice)
        lg = torch.cat([model(input_ids=x[i:i + 2], logits_to_keep=P['keep']).logits.float() for i in range(0, x.size(0), 2)])
    if not torch.isfinite(lg).all():
        raise RuntimeError('non-finite logits')
    refp = os.path.join(A.workdir, 'ref_logits.pt')
    if cfg.get('ref'):
        torch.save(lg.cpu(), refp)
    elif os.path.exists(refp):
        r = torch.load(refp).to(dev)
        d = (lg - r).abs()
        res['num'] = dict(max_abs=d.max().item(), mean_abs=d.mean().item(),
                          top1=(lg.argmax(-1) == r.argmax(-1)).float().mean().item(),
                          kl=torch.nn.functional.kl_div(lg.log_softmax(-1), r.log_softmax(-1), log_target=True,
                                                        reduction='batchmean').item() / lg.size(1))
    del lg

    def gen(x, n):
        return model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n,
                              do_sample=False, eos_token_id=None, pad_token_id=0)

    # ---- greedy tokens vs shipped ----
    G = spec['greedy']
    with torch.no_grad():
        toks = gen(ids(G['B'], G['T'], 99), G['n'])[:, G['T']:].cpu()
    tp = os.path.join(A.workdir, 'shipped_tokens.pt')
    if cfg.get('save_tokens'):
        torch.save(toks, tp)
    elif os.path.exists(tp) and not cfg.get('ref'):
        s = torch.load(tp)
        same = (toks == s)
        first = [int((~row).nonzero()[0]) if (~row).any() else row.numel() for row in same]
        res['greedy'] = dict(match=same.float().mean().item(), first_diverge=first)
    if cfg.get('ref'):
        res['ok'] = True; dump(); sys.exit(0)

    def timed(fn, it):
        ts = []
        for _ in range(it):
            torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    torch.cuda.reset_peak_memory_stats()
    # round-robin over workloads, R rounds, median per workload: slow drift (clock, other tenants) hits all workloads alike
    R = spec.get('rounds', 3)
    jobs = []
    with torch.no_grad():
        for w in spec['prefill']:
            x = ids(w['B'], w['T'], 7)
            f = (lambda x: lambda: model(input_ids=x, logits_to_keep=1))(x)
            timed(f, 2)
            jobs.append((f"prefill_b{w['B']}_t{w['T']}", lambda f=f, w=w: w['B'] * w['T'] / timed(f, spec.get('iters', 5))))
        for w in spec['decode']:
            x = ids(w['B'], w['T'], 8)
            n = w['n']
            timed(lambda: gen(x, n), 1)
            def dj(x=x, n=n, B=w['B']):
                t1 = timed(lambda: gen(x, 1), 3)
                tn = timed(lambda: gen(x, n + 1), 3)
                return B * n / max(tn - t1, 1e-6)
            jobs.append((f"decode_b{w['B']}", dj))
        samples = {k: [] for k, _ in jobs}
        for _ in range(R):
            for k, fn in jobs:
                samples[k].append(fn())
    perf = {k: statistics.median(v) for k, v in samples.items()}
    res['perf_cv'] = {k: (statistics.pstdev(v) / statistics.mean(v)) for k, v in samples.items()}
    res['perf'] = perf
    res['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30

    if A.profile:
        from torch.profiler import profile, ProfilerActivity
        cats = {}
        rules = [('moe_gemm', ('grouped', '_k_moe', 'bmm')), ('gemm', ('gemm', 'cutlass', 'nvjet', 'sm90', 'sm100', 'sm120', 'xmma')),
                 ('attention', ('flash', 'fmha', 'attn', 'sdpa', 'softmax')), ('route_sort', ('topk', 'sort', 'radix', 'scan', 'bincount', 'index', 'gather', 'scatter')),
                 ('memcpy', ('memcpy', 'memset', 'copy')), ('elementwise', ('elementwise', 'vectorized', 'reduce', 'triton'))]
        out = {}
        for name, fn in (('prefill', lambda: model(input_ids=ids(spec['prefill'][0]['B'], spec['prefill'][0]['T'], 7), logits_to_keep=1)),
                         ('decode', lambda: gen(ids(spec['decode'][0]['B'], spec['decode'][0]['T'], 8), 16))):
            with torch.no_grad():
                fn(); torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
                    t = time.perf_counter(); fn(); torch.cuda.synchronize(); wall = time.perf_counter() - t
            c = {}
            n_k = 0
            for e in p.key_averages():
                if e.device_type.name != 'CUDA' or e.self_device_time_total <= 0:
                    continue
                k = e.key.lower(); n_k += e.count
                cat = next((cn for cn, pats in rules if any(s in k for s in pats)), 'other')
                c[cat] = c.get(cat, 0) + e.self_device_time_total / 1e3
            busy = sum(c.values())
            out[name] = dict(wall_ms=wall * 1e3, gpu_busy_ms=busy, idle_ms=max(wall * 1e3 - busy, 0), kernels=n_k,
                             by_cat_ms={k: round(v, 3) for k, v in sorted(c.items(), key=lambda kv: -kv[1])})
        res['profile'] = out
    res['ok'] = True
except SystemExit:
    raise
except BaseException as e:   # noqa: BLE001  (OOM, Triton compile errors: the trial fails, the engine goes on)
    res['error'] = f'{type(e).__name__}: {str(e)[:400]}'
dump()
