"""Smoke test of arch17 variants on a GPU: forward/backward, param counts, compile, gradient flow. usage: arch17_test.py [gdn|mhc|gdn+mhc|base ...]"""
import json, os, sys, time, torch
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import keyframe_train_take5_v4 as K, keyframe_extreme_backend as backend, kf12_model as KF
backend.configure_performance(True); backend.enable_fa4()
import arch17
c = K.Cfg()
for k, v in json.load(open('runs17/cfg_proxy65.json')).items():
    setattr(c, k, v)
B, T = 4, 4096
g = torch.Generator().manual_seed(0)
rows = torch.randint(3, c.vocab, (B, T + 1), generator=g)
rows[:, 1000] = 0; rows[1, 2500] = 0                                    # EOT boundaries
masks = KF.masks_from_cpu(rows[:, :-1].numpy(), c)
idx, tgt = rows[:, :-1].cuda(), rows[:, 1:].cuda()
for arch in sys.argv[1:] or ['base', 'gdn', 'mhc', 'gdn+mhc']:
    torch.manual_seed(0)
    model = (KF.Model12(c) if arch == 'base' else arch17.build(c, arch))
    model.init_weights(17); model = model.cuda()
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    n_all = sum(p.numel() for p in model.parameters()); n_adamw = sum(p.numel() for p in model.parameters() if getattr(p, 'adamw', False))
    for compiled in (False, True):
        if compiled:
            for b in model.blocks:
                b.compile(dynamic=False)
        try:
            t0 = time.time()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, aux = model(idx, tgt, masks)
            (loss + aux).backward(); torch.cuda.synchronize()
            gn = sum(p.grad.float().norm() ** 2 for p in model.parameters() if p.grad is not None) ** .5
            nog = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
            print(json.dumps(dict(arch=arch, compiled=compiled, loss=round(loss.item(), 4), gnorm=round(gn.item(), 4), params_M=round(n_all / 1e6, 2),
                                  adamw_params=n_adamw, no_grad=nog[:6], n_no_grad=len(nog), s=round(time.time() - t0, 1))), flush=True)
            model.zero_grad(set_to_none=True)
        except Exception as e:
            import traceback; print(json.dumps(dict(arch=arch, compiled=compiled, error=f'{type(e).__name__}: {str(e)[:300]}')), flush=True)
            traceback.print_exc(limit=3)
            break
    del model; torch.cuda.empty_cache()
