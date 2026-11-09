#!/usr/bin/env python3
"""Mid-training of the Keyframe E06 3.3B MoE (cl100k, untied head, softcap 30, global RoPE theta 1e6).

Same loop as train_text13.py (NorMuon trunk, bf16 shadow weights, FA4, fused CE, router-bias balancing, optional DiLoCo),
with what E06 needs: its own loader (restores the RoPE metadata), EOT 100257 with the backend's document masks,
uint32 reels from retok14_cl100k.py, and the untied head trained by AdamW beside the embedding.
Env KF_E06_FP8=dense,moe turns on the model's FP8 compute path; KF_E06_TIME=1 logs a per-phase step breakdown.
E06 final.pt is already an SFT checkpoint, so the defaults are conservative: peak 3e-4, short warmup, linear decay to 0.
usage: train_e06_mid.py --init /opt/e06/final.pt --reels /opt/data14/reels_cl --mix "a=.1,..." --steps 2000 --out runs14/e06mid
"""
import argparse, glob, json, os, subprocess, time
import numpy as np, torch
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
from keyframe_extreme_bench import load_model
import kf12_reels
from kf12_reels import MixedReels
from kf13_opt import NorMuon
from outer_sync import OuterSync
from omni_lr_schedule import lr_factor

EOT = 100257
kf12_reels.DTYPE, kf12_reels.EXT = np.uint32, 'u32'


def clients():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, timeout=20, check=True)
    return {int(x) for x in q.stdout.split()} - {os.getpid()}


class Prefetch:
    """Background producer of training micro-batches. The CPU work per micro-batch (reel reads into pinned memory and
    the document-boundary offsets FA4 needs) runs here, ahead of the GPU; the training loop only issues non-blocking
    copies. Without it, backend.masks_from_cpu's synchronous torch.tensor(..., device='cuda') waits for all queued GPU
    work every micro-batch and the 2.6 s/step of CPU work cannot overlap with compute.
    The reels state saved in a checkpoint is up to `depth` micro-batches ahead of what was trained (a resume skips them)."""
    def __init__(self, reels, micro, eot, depth=4):
        import queue, threading
        self.reels, self.micro, self.eot = reels, micro, eot
        self.q = queue.Queue(maxsize=depth); self.halt = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True); self.t.start()

    def close(self):
        """Stop and join the producer before interpreter exit: a daemon thread killed inside a torch call aborts the
        process ('terminate called without an active exception', exit 134 after step 2000 of e06mid16x2)."""
        import queue
        self.halt.set()
        while self.t.is_alive():
            try:
                self.q.get(timeout=0.5)               # unblock a producer waiting on a full queue
            except queue.Empty:
                pass
            self.t.join(timeout=0.5)

    def run(self):
        try:
            self._run()
        except BaseException as e:                          # hand the error to the training loop instead of hanging it
            self.q.put(e)

    def _run(self):
        while not self.halt.is_set():
            rr = self.reels.next(self.micro)                # pinned int64 [micro, seq + 1]
            rows = rr[:, :-1].numpy(); b, t = rows.shape
            bounds = []
            for i in range(b):
                st = np.unique(np.concatenate(([0], np.flatnonzero(rows[i] == self.eot), [t])))
                bounds.extend((i * t + st[:-1]).tolist())
            bounds.append(b * t)
            off = np.asarray(bounds, dtype=np.int32)
            self.q.put((rr, torch.from_numpy(off).pin_memory(), int(np.diff(off).max())))

    def get(self, c):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise RuntimeError('data prefetch thread failed') from item
        rr, off, max_seq = item
        cu = off.cuda(non_blocking=True)
        return rr, (backend.VarlenMask(cu, max_seq, c.window), backend.VarlenMask(cu, max_seq, 0))


def keep_present(root, mix):
    out = []
    for item in mix.split(','):
        name = item.split('=')[0]
        if any(os.path.getsize(f) > 8193 * 4 for f in glob.glob(f'{root}/{name}/*.u32')):
            out.append(item)
    return ','.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--out', required=True); ap.add_argument('--reels', required=True); ap.add_argument('--mix', required=True)
    ap.add_argument('--steps', type=int, required=True); ap.add_argument('--stop-step', type=int, default=0)
    ap.add_argument('--micro', type=int, default=16); ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--emb-lr', type=float, default=5e-5); ap.add_argument('--router-bias-lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=100); ap.add_argument('--save-every', type=int, default=250); ap.add_argument('--seed', type=int, default=20261108)
    ap.add_argument('--outer-every', type=int, default=0); ap.add_argument('--outer-dir', default=''); ap.add_argument('--worker-id', type=int, default=0); ap.add_argument('--num-workers', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--share-gpu', action='store_true'); ap.add_argument('--no-save', action='store_true')
    a = ap.parse_args()
    ck = sorted(glob.glob(f'{a.out}/step_*.pt'))
    if ck and not a.resume:
        raise SystemExit('Output has checkpoints; pass --resume or choose a new directory')
    if not a.share_gpu and clients():
        print(json.dumps(dict(event='gpu_busy'))); raise SystemExit(75)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    K.EOT = EOT
    for part in filter(None, os.environ.get('KF_E06_FP8', '').split(',')):    # 'dense', 'moe': FP8 rowwise e4m3 compute
        K.FP8[part] = True                                                  # (fwd + input grads; weight grads bf16)
    timing = os.environ.get('KF_E06_TIME') == '1'                           # per-phase step breakdown in the log
    backend.configure_performance(True); backend.enable_fa4()
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    model, c, meta = load_model(a.init, 4096)
    assert K.EOT == EOT and model.head.weight is not model.emb.weight
    for b in model.blocks:
        b.compile(dynamic=False)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')):
            continue
        (router if n.endswith('router') else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    oa = torch.optim.AdamW([dict(params=[model.emb.weight], lr=a.emb_lr, weight_decay=0.), dict(params=[model.head.weight], lr=a.emb_lr, weight_decay=0.),
                            dict(params=router, lr=a.lr * .1, weight_decay=0.), dict(params=flat, lr=a.lr, weight_decay=0.)],
                           betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups
    base = [g['lr'] for g in groups]
    shadow = K.Shadow(model)
    mix = keep_present(a.reels, a.mix)
    reels = MixedReels(a.reels, mix, c.seq, a.seed + 100003 * a.worker_id)
    step = 0
    pre = None
    if ck:
        sd = torch.load(ck[-1], map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(sd['model']); om.load_state_dict(sd['om']); oa.load_state_dict(sd['oa']); reels.load_state(sd['reels']); step = sd['step']
        groups = om.param_groups + oa.param_groups
    os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', step=step, args=vars(a), mix=mix, init_meta=dict(round=meta.get('round'), rope=meta.get('rope')),
              params=sum(p.numel() for p in model.parameters()), pool=reels.tokens))
    outer = OuterSync(list(model.parameters()), [m.bias for m in moes], a.outer_dir, a.worker_id, a.num_workers, a.outer_every, step=step, emit=emit) if a.outer_every else None
    t0, seen = time.time(), 0
    if os.environ.get('KF_E06_PREFETCH', '1') == '1':
        pre = Prefetch(reels, a.micro, EOT)
    while step < (a.stop_step or a.steps):
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, a.steps - a.warmup)
        for g, b in zip(groups, base):
            g['lr'] = b * f
        total = torch.zeros((), device='cuda'); td = 0.0
        if timing:
            torch.cuda.synchronize(); tp0 = time.time()
        with shadow.on(train=True):
            for _ in range(a.accum):
                t_ = time.time()
                if pre:
                    rr, mk = pre.get(c)
                    g = rr.cuda(non_blocking=True)           # one contiguous pinned copy, then slice on the GPU
                    x, y = g[:, :-1].contiguous(), g[:, 1:].contiguous()
                else:
                    rr = reels.next(a.micro)
                    x, y = rr[:, :-1].cuda(non_blocking=True), rr[:, 1:].cuda(non_blocking=True)
                    mk = backend.masks_from_cpu(rr[:, :-1].numpy(), c)
                td += time.time() - t_
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, aux = model(x, y, mk)
                (loss / a.accum + aux / a.accum).backward()
                total += loss.detach() / a.accum
        if timing:
            torch.cuda.synchronize(); tp1 = time.time()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if timing:
            torch.cuda.synchronize(); tp2 = time.time()
        om.step()
        if timing:
            torch.cuda.synchronize(); tp3 = time.time()
        oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        if timing:
            torch.cuda.synchronize(); tp4 = time.time()
            if step % 10 == 9:
                emit(dict(step=step + 1, timing=dict(fwd_bwd=round(tp1 - tp0, 3), data_cpu=round(td, 3), clip=round(tp2 - tp1, 3),
                                                      muon=round(tp3 - tp2, 3), adamw=round(tp4 - tp3, 3))))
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
            # same keys as E06's own checkpoints, so eval_e06.py / load_model read these directly
            torch.save(dict(model=model.state_dict(), cfg=meta.get('cfg'), rope=meta.get('rope'), step=step, mode='mid',
                            om=om.state_dict(), oa=oa.state_dict(), reels=reels.state()), f'{a.out}/step_{step:07d}.pt.tmp')
            os.replace(f'{a.out}/step_{step:07d}.pt.tmp', f'{a.out}/step_{step:07d}.pt')
    if pre:
        pre.close()
    emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()
