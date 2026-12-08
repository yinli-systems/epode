#!/usr/bin/env python3
"""Short LM throughput/profile bench on synthetic tokens. Starts only on an idle GPU, stops if any other CUDA client appears,
and caps its own memory so a neighbour that starts mid-run still fits."""
import contextlib, json, os, subprocess, sys, time
import numpy as np, torch
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend

CONFIGS = {
    'old_500m': dict(tied=False, cfg=dict(vocab=100352, d=768, n_layer=14, n_head=6, n_kv=2, dense_ff=2048, n_exp=16, top_k=4, exp_ff=320, shared_ff=768)),
    'old_top2': dict(tied=False, cfg=dict(vocab=100352, d=768, n_layer=14, n_head=6, n_kv=2, dense_ff=2048, n_exp=16, top_k=2, exp_ff=320, shared_ff=768)),
    'v12_64k': dict(tied=True, cfg=dict(vocab=65536, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=32, top_k=4, exp_ff=192, shared_ff=512)),
    'v12_48k': dict(tied=True, cfg=dict(vocab=49152, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=32, top_k=4, exp_ff=192, shared_ff=512)),
    'v12_32k': dict(tied=True, cfg=dict(vocab=32768, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=32, top_k=4, exp_ff=192, shared_ff=512)),
    'final': dict(tied=True, cfg=dict(vocab=49152, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=38, top_k=4, exp_ff=192, shared_ff=512)),
    'final_fp8d': dict(tied=True, fp8='dense', cfg=dict(vocab=49152, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=38, top_k=4, exp_ff=192, shared_ff=512)),
    'final_fp8m': dict(tied=True, fp8='moe', cfg=dict(vocab=49152, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=38, top_k=4, exp_ff=192, shared_ff=512)),
    'v12_32k_e16': dict(tied=True, cfg=dict(vocab=32768, d=1024, n_layer=12, n_head=8, n_kv=2, dense_ff=2048, n_exp=16, top_k=2, exp_ff=384, shared_ff=512)),
}


def clients():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=20, check=True)
    return {int(x) for x in q.stdout.split()} - {os.getpid()}


def run(name, spec, micro, steps, profile, accum=1):
    K.FP8.update(dense=spec.get('fp8') == 'dense', moe=spec.get('fp8') == 'moe')
    c = K.Cfg()
    for k, v in spec['cfg'].items():
        setattr(c, k, v)
    c.seq = 4096
    model = (KF.Model12 if spec['tied'] else K.Model)(c)
    model.init_weights(1)
    model = model.cuda()
    if spec['tied']:
        assert model.head.weight is model.emb.weight
    for b in model.blocks:
        b.compile(dynamic=False)
    muon, rest, flat = [], [], []
    for n, p in model.named_parameters():
        (muon if p.dim() >= 2 and not n.startswith(('emb', 'head')) and not n.endswith('router') else flat).append(p)
    om = K.Muon(muon, lr=1e-3)
    oa = torch.optim.AdamW(flat, lr=1e-3, betas=(.9, .95), fused=True)
    shadow = K.Shadow(model)
    rng = np.random.default_rng(0)
    rows = rng.integers(10, c.vocab, (micro, c.seq + 1))
    rows[:, ::1500] = K.EOT
    rr = torch.from_numpy(rows)
    x, y = rr[:, :-1].cuda(), rr[:, 1:].cuda()
    masks = backend.masks_from_cpu(rr[:, :-1].numpy(), c)

    def step():
        with shadow.on(train=True):
            for _ in range(accum):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, aux = model(x, y, masks)
                (loss + aux).backward()
        om.step(); oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        for b in model.blocks:
            if b.is_moe:
                b.ffn.load.zero_()
        return loss

    for _ in range(4):
        step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(steps):
        loss = step()
    torch.cuda.synchronize(); dt = (time.time() - t) / steps
    tok = accum * micro * c.seq / dt
    rep = KF.parameter_report(c, 0, 0)
    mm = rep['active_with_head']
    out = dict(config=name, micro=micro, accum=accum, tok_s=round(tok), ms_step=round(dt * 1e3, 1), params_lm=rep['language'], active=mm,
               model_tflops=round(6 * mm * tok / 1e12, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1), loss=round(float(loss), 3))
    if os.environ.get('KF_CPROF'):
        import cProfile, io, pstats
        pr = cProfile.Profile(); pr.enable(); step(); torch.cuda.synchronize(); pr.disable()
        buf = io.StringIO(); pstats.Stats(pr, stream=buf).sort_stats('tottime').print_stats(22)
        print('CPROF\n' + buf.getvalue()[-3800:], flush=True)
    if profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            step(); torch.cuda.synchronize()
        ka = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
        total = sum(e.self_device_time_total for e in ka) or 1
        out['gpu_busy_ms'] = round(total / 1e3, 1)
        out['top_kernels'] = [(e.key[:64], round(100 * e.self_device_time_total / total, 1)) for e in ka[:14]]
    print('BENCH ' + json.dumps(out), flush=True)
    del model, om, oa, shadow
    torch._dynamo.reset(); torch.cuda.empty_cache()


def main():
    names = sys.argv[1].split(','); micro = int(sys.argv[2]); steps = int(sys.argv[3]); accum = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if clients():
        raise SystemExit('GPU_BUSY: not starting')
    torch.cuda.set_per_process_memory_fraction(.2)     # ~55 GB of 275 GB
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    import sft_masked_ce; sft_masked_ce.install()
    for i, name in enumerate(names):
        if clients():
            raise SystemExit('GPU_BUSY: stopping before ' + name)
        run(name, CONFIGS[name], micro, steps, profile=True, accum=accum)
    print('BENCH_DONE', flush=True)


if __name__ == '__main__':
    main()
