#!/usr/bin/env python3
"""Text-only 500M MoE for v13: knowledge-first data, NorMuon with cautious decay, two DiLoCo workers, even expert load.

Uses the proven pieces: FA4 attention, fused CE, Muon on trunk matrices, bf16 shadow weights, router-bias balancing.
Stages: run `--stop-step` for the stable phase, then `--resume` with a higher-quality --mix for the decay phase.
Refuses to start beside another CUDA client unless --share-gpu is given; never overwrites a run without --resume.
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np, torch
import keyframe_train_take5_v4 as K
import kf12_model as KF
from kf12_reels import MixedReels
from kf13_opt import NorMuon
from outer_sync import OuterSync
from omni_lr_schedule import lr_factor
import keyframe_extreme_backend as backend


def clients():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=20, check=True)
    return {int(x) for x in q.stdout.split()} - {os.getpid()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--reels', required=True); ap.add_argument('--mix', required=True)
    ap.add_argument('--cfg', required=True); ap.add_argument('--steps', type=int, required=True); ap.add_argument('--stop-step', type=int, default=0)
    ap.add_argument('--micro', type=int, default=32); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--emb-lr', type=float, default=3e-4); ap.add_argument('--router-bias-lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=300); ap.add_argument('--decay-steps', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=1000); ap.add_argument('--seed', type=int, default=20261106)
    ap.add_argument('--outer-every', type=int, default=0); ap.add_argument('--outer-dir', default=''); ap.add_argument('--worker-id', type=int, default=0); ap.add_argument('--num-workers', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--share-gpu', action='store_true'); ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--init', default='', help='start from these weights (and MoE balancing biases) with fresh optimizers, data order and step 0')
    ap.add_argument('--fp8', default='', help='dense, moe or dense,moe: forward and input-gradient GEMMs in FP8; weight gradients stay BF16')
    a = ap.parse_args()
    for part in filter(None, a.fp8.split(',')):
        if part not in K.FP8:
            raise SystemExit(f'unknown --fp8 part {part}')
        K.FP8[part] = True
    ck = sorted(glob.glob(f'{a.out}/step_*.pt'))
    if ck and not a.resume:
        raise SystemExit('Output has checkpoints; pass --resume or choose a new directory')
    if not a.share_gpu and clients():
        print(json.dumps(dict(event='gpu_busy'))); raise SystemExit(75)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    KF.compile_muon()
    c = K.Cfg()
    for k, v in json.load(open(a.cfg)).items():
        setattr(c, k, v)
    model = KF.Model12(c); model.init_weights(a.seed); model = model.cuda()
    with torch.no_grad():                       # LayerNorm scaling: depth l starts at 1/sqrt(l)
        for i, b in enumerate(model.blocks, 1):
            b.n1.weight.fill_(i ** -.5); b.n2.weight.fill_(i ** -.5)
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    assert model.head.weight is model.emb.base.weight
    for b in model.blocks:
        b.compile(dynamic=False)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')):
            continue
        (router if n.endswith('router') else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.base.weight], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * .1, weight_decay=0.),
                            dict(params=flat, lr=a.lr, weight_decay=0.)], betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups
    base = [g['lr'] for g in groups]
    shadow = K.Shadow(model)
    reels = MixedReels(a.reels, a.mix, c.seq, a.seed + 100003 * a.worker_id)
    step = 0
    if a.init and not ck:
        sd = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
        missing, unexpected = model.load_state_dict(sd['model'], strict=False)
        if missing or unexpected:
            raise SystemExit(f'--init does not match the model: missing {missing[:4]} unexpected {unexpected[:4]}')
        print(json.dumps(dict(event='init', path=a.init, step_of_source=sd.get('step'))), flush=True)
        del sd
    if ck:
        sd = torch.load(ck[-1], map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(sd['model']); om.load_state_dict(sd['om']); oa.load_state_dict(sd['oa']); reels.load_state(sd['reels']); step = sd['step']
        groups = om.param_groups + oa.param_groups
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', step=step, args=vars(a), params=sum(p.numel() for p in model.parameters()), report=KF.parameter_report(c, 0, 0), pool=reels.tokens))
    outer = OuterSync(list(model.parameters()), [m.bias for m in moes], a.outer_dir, a.worker_id, a.num_workers, a.outer_every, step=step, emit=emit) if a.outer_every else None
    t0, seen = time.time(), 0
    while step < (a.stop_step or a.steps):
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, a.decay_steps)
        for g, b in zip(groups, base):
            g['lr'] = b * f
        total = torch.zeros((), device='cuda')
        with shadow.on(train=True):
            for _ in range(a.accum):
                rr = reels.next(a.micro)
                x, y = rr[:, :-1].cuda(non_blocking=True), rr[:, 1:].cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, aux = model(x, y, backend.masks_from_cpu(rr[:, :-1].numpy(), c))
                (loss / a.accum + aux / a.accum).backward()
                total += loss.detach() / a.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        om.step(); oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes])
            for m in moes:
                m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()
        step += 1; seen += a.accum * a.micro * c.seq
        if outer and step % a.outer_every == 0:
            outer.sync(step)
        if step % 10 == 0 or step == 1:
            torch.cuda.synchronize(); dt = time.time() - t0
            cv = (loads.std(1) / loads.mean(1)).max().item()
            emit(dict(step=step, loss=round(total.item(), 4), gnorm=round(float(gn), 3), lr=round(groups[0]['lr'], 7), tok_s=round(seen / dt), router_cv=round(cv, 3),
                      peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1), epochs=reels.epochs()))
            t0, seen = time.time(), 0
        if not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps)):
            torch.save(dict(model=model.state_dict(), om=om.state_dict(), oa=oa.state_dict(), reels=reels.state(), step=step, cfg=vars(c) if hasattr(c, '__dict__') else None), f'{a.out}/step_{step:07d}.pt.tmp')
            os.replace(f'{a.out}/step_{step:07d}.pt.tmp', f'{a.out}/step_{step:07d}.pt')
    emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()
