"""Supervised post-training (SFT) of Epode Verse 1B / Canto 3.3B on packed chat data, on the native training stack:
the models' own classes (kf12_model.Model12 + ScaledEmbedding for Verse, keyframe_train_take5_v4.Model for Canto),
FA4 varlen attention with document boundaries at EOT, bf16 shadow weights, NorMuon on trunk matrices + AdamW on embedding /
head / router / vectors, per-block torch.compile, router-bias balancing (as pretraining, smaller rate), a prefetch thread.
Loss: token cross-entropy on positions with mask 1 (assistant content + end-of-turn; every token of replay text), summed
over the step's micro-batches and divided by the step's number of such tokens (no per-sequence or per-micro bias).
Data: pack_sft.py output DIR/{rows.bin uint32 [N, seq+1], mask.bin uint8 [N, seq+1], meta.json}; DIR_val the same.
Checkpoints: weights only, {'model', 'cfg', 'rope', 'step', 'kind'} (hf_port.build / export_small.py read them).
usage: train_chat.py --kind verse1b|canto3b|saga7b --init BASE.pt --data DIR --out OUT --steps N [--lr 1e-4 ...]"""
import argparse, json, os, queue, threading, time
import numpy as np, torch
import keyframe_extreme_backend as backend
import keyframe_train_take5_v4 as K
ORIG_EOT, ORIG_MASKS = K.EOT, backend.masks_from_cpu
from kf13_opt import NorMuon
from omni_lr_schedule import lr_factor

EOT = {'verse1b': 0, 'canto3b': 100257, 'saga7b': 0}

# The fused linear-CE (video_model_perf.linear_ce, picked by configure_performance) gathers every target, so -100 cannot
# go in. Only the loss positions enter it: same sum, and the head GEMM skips the context tokens. Model.forward divides by
# all positions; train_chat rescales by positions / loss tokens.
import video_model_perf as _vmp
_lce = _vmp.linear_ce
def _masked_linear_ce(x, w, t, cap, chunk=1024, use_triton=False):
    keep = t != -100
    return _lce(x[keep], w, t[keep], cap, chunk, use_triton)
_vmp.linear_ce = _masked_linear_ce


def load(kind, path):
    if kind in ('verse1b', 'saga7b'):                                 # Saga 7B = the same Model12 family (2026-11-22)
        import kf12_model as KF                                       # sets K.EOT = 0 (its tokenizer)
        K.ROPE['theta_global'] = 0.0
        sd = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        c = K.Cfg()
        cfgf = 'kf14_A_cfg.json' if kind == 'verse1b' else 'kf7b65_cfg.json'
        for k, v in json.load(open('/opt/keyframe-v12-20261106/' + cfgf)).items(): setattr(c, k, v)
        model = KF.Model12(c)
        model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
        sdm = {k: v.float() if v.is_floating_point() else v for k, v in sd['model'].items()}   # f16 exports -> fp32 master
        miss, unexp = model.load_state_dict(sdm, strict=False)
        miss = [m for m in miss if m != 'head.weight']
        assert not miss and not unexp, (miss[:4], unexp[:4])
        assert model.head.weight is model.emb.base.weight
        meta = dict(cfg=vars(c), rope={'theta_global': 0.0})
        return model.cuda(), c, meta
    from keyframe_extreme_bench import load_model                    # restores E06's RoPE metadata, EOT 100257
    K.EOT, backend.masks_from_cpu = ORIG_EOT, ORIG_MASKS
    model, c, meta = load_model(path, 4096)
    K.EOT = 100257
    assert model.head.weight is not model.emb.weight
    return model, c, dict(cfg=meta.get('cfg') or vars(c), rope=meta.get('rope'))


def doc_starts(row, eot):
    """Document starts at EOT; a run of EOT padding is one segment (as kf12_model.masks_from_cpu)."""
    e = np.flatnonzero(row == eot)
    return e[np.r_[True, np.diff(e) > 1]] if e.size else e


class Packed:
    def __init__(s, d, seq):
        m = json.load(open(f'{d}/meta.json')); assert m['seq'] == seq, (m['seq'], seq)
        s.n = m['rows']; s.rows = np.memmap(f'{d}/rows.bin', dtype=np.uint32, mode='r', shape=(s.n, seq + 1))
        s.mask = np.memmap(f'{d}/mask.bin', dtype=np.uint8, mode='r', shape=(s.n, seq + 1)); s.meta = m


class Prefetch:
    """Producer of whole optimizer steps: accum micro-batches (pinned ids / targets, FA4 document offsets) and the step's
    count of loss tokens, one epoch-permutation after another."""
    def __init__(s, data, micro, accum, eot, seed, start_step=0, depth=3):
        s.d, s.micro, s.accum, s.eot = data, micro, accum, eot
        s.rng = np.random.default_rng(seed); s.perm, s.pos, s.epoch = s.rng.permutation(data.n), 0, 0
        for _ in range(start_step * micro * accum): s._take()
        s.q = queue.Queue(maxsize=depth); s.halt = threading.Event()
        s.t = threading.Thread(target=s.run, daemon=True); s.t.start()

    def _take(self):
        if self.pos >= self.d.n:
            self.perm, self.pos, self.epoch = self.rng.permutation(self.d.n), 0, self.epoch + 1
        i = self.perm[self.pos]; self.pos += 1; return i

    def run(self):
        try:
            while not self.halt.is_set():
                step, valid = [], 0
                for _ in range(self.accum):
                    idx = np.sort([self._take() for _ in range(self.micro)])
                    ids = np.asarray(self.d.rows[idx], dtype=np.int64); m = np.asarray(self.d.mask[idx], dtype=np.bool_)
                    x = ids[:, :-1]; y = np.where(m[:, 1:], ids[:, 1:], -100)
                    b, t = x.shape; bounds = []
                    for r in range(b):
                        st = np.unique(np.concatenate(([0], doc_starts(x[r], self.eot), [t])))
                        bounds.extend((r * t + st[:-1]).tolist())
                    bounds.append(b * t); off = np.asarray(bounds, dtype=np.int32)
                    valid += int((y != -100).sum())
                    step.append((torch.from_numpy(x).pin_memory(), torch.from_numpy(y).pin_memory(), torch.from_numpy(off).pin_memory(), int(np.diff(off).max())))
                self.q.put((step, valid, self.epoch + self.pos / self.d.n))
        except BaseException as e:
            self.q.put(e)

    def get(self):
        it = self.q.get()
        if isinstance(it, BaseException): raise RuntimeError('prefetch failed') from it
        return it

    def close(self):
        self.halt.set()
        while self.t.is_alive():
            try: self.q.get(timeout=0.5)
            except queue.Empty: pass
            self.t.join(timeout=0.5)


def to_dev(mb, c):
    x, y, off, mx = mb
    cu = off.cuda(non_blocking=True)
    return x.cuda(non_blocking=True), y.cuda(non_blocking=True), (backend.VarlenMask(cu, mx, c.window), backend.VarlenMask(cu, mx, 0))


@torch.no_grad()
def val_loss(model, shadow, val, c, eot, rows=96, micro=8):
    """Masked mean loss over the first `rows` validation rows (fixed set for every checkpoint)."""
    model.eval(); tot, cnt = 0.0, 0
    with shadow.on(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, min(rows, val.n), micro):
            ids = np.asarray(val.rows[i:i + micro], dtype=np.int64); m = np.asarray(val.mask[i:i + micro], dtype=np.bool_)
            x = ids[:, :-1]; y = np.where(m[:, 1:], ids[:, 1:], -100); b, t = x.shape; bounds = []
            for r in range(b):
                st = np.unique(np.concatenate(([0], doc_starts(x[r], eot), [t]))); bounds.extend((r * t + st[:-1]).tolist())
            bounds.append(b * t); off = np.asarray(bounds, dtype=np.int32)
            xx, yy, mk = to_dev((torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(off), int(np.diff(off).max())), c)
            loss, _ = model(xx, yy, mk); n = int((y != -100).sum())
            tot += float(loss) * x.size; cnt += n
    model.train()
    return tot / max(1, cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True); ap.add_argument('--init', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--micro', type=int, default=16); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--emb-lr', type=float, default=1e-5)
    ap.add_argument('--flat-lr', type=float, default=0.); ap.add_argument('--router-bias-lr', type=float, default=2e-4)
    ap.add_argument('--warmup', type=int, default=30); ap.add_argument('--decay-frac', type=float, default=1.0, help='fraction of steps in the linear decay to 0')
    ap.add_argument('--save-every', type=int, default=250); ap.add_argument('--val-every', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261118); ap.add_argument('--stop-step', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch._dynamo.config.recompile_limit = 64
    backend.configure_performance(True); backend.enable_fa4()
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)
    model, c, meta = load(a.kind, a.init)
    eot = EOT[a.kind]; assert K.EOT == eot
    for b in model.blocks: b.compile(dynamic=False)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    muon, router, flat = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(('emb', 'head')): continue
        (router if n.endswith('router') else muon if p.dim() >= 2 else flat).append(p)
    om = NorMuon(muon, lr=a.lr, orthogonalize=K.newton_schulz)
    emb_w = model.emb.base.weight if a.kind in ('verse1b', 'saga7b') else model.emb.weight
    ag = [dict(params=[emb_w], lr=a.emb_lr, weight_decay=0.), dict(params=router, lr=a.lr * .1, weight_decay=0.),
          dict(params=flat, lr=a.flat_lr or a.lr, weight_decay=0.)]
    if a.kind == 'canto3b': ag.append(dict(params=[model.head.weight], lr=a.emb_lr, weight_decay=0.))
    oa = torch.optim.AdamW(ag, betas=(.9, .95), eps=1e-10, fused=True)
    groups = om.param_groups + oa.param_groups; base = [g['lr'] for g in groups]
    shadow = K.Shadow(model)
    data, val = Packed(a.data, c.seq), (Packed(a.data + '_val', c.seq) if os.path.exists(a.data + '_val/meta.json') else None)
    log = open(f'{a.out}/log.jsonl', 'a')
    def emit(d):
        d = dict(time=round(time.time(), 1), **d); log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)
    emit(dict(event='start', args=vars(a), rows=data.n, data_meta=data.meta, params=sum(p.numel() for p in model.parameters())))
    if val is not None: emit(dict(step=0, val_loss=round(val_loss(model, shadow, val, c, eot), 5)))
    pre = Prefetch(data, a.micro, a.accum, eot, a.seed)
    decay = max(1, int(a.steps * a.decay_frac) - a.warmup)
    step, t0, seen, seen_loss = 0, time.time(), 0, 0
    def save(tag):
        sd = {k: (v.detach().to('cpu', torch.bfloat16) if v.is_floating_point() and v.dim() >= 2 and not k.endswith('router') else v.detach().cpu())
              for k, v in model.state_dict().items()}
        p = f'{a.out}/{tag}.pt'
        torch.save(dict(model=sd, cfg=meta['cfg'], rope=meta['rope'], step=step, kind=a.kind, mode='chat_sft', args=vars(a)), p + '.tmp')
        os.replace(p + '.tmp', p); emit(dict(event='saved', step=step, path=p))
    while step < (a.stop_step or a.steps):
        f = lr_factor(step, a.steps, a.warmup, 'wsd', 0, decay)
        for g, b in zip(groups, base): g['lr'] = b * f
        mbs, valid, ep = pre.get()
        total = torch.zeros((), device='cuda')
        with shadow.on(train=True):
            for mb in mbs:
                x, y, mk = to_dev(mb, c)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, aux = model(x, y, mk)                       # loss = sum CE / (micro * seq)
                l = loss * (x.numel() / valid)
                (l + aux / len(mbs)).backward(); total += l.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        om.step(); oa.step(); backend.clear_head_cache()
        om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        with torch.no_grad():
            loads = torch.stack([m.load for m in moes])
            for m in moes:
                m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()
        step += 1; seen += a.accum * a.micro * c.seq; seen_loss += valid
        if step % 10 == 0 or step == 1:
            torch.cuda.synchronize(); dt = time.time() - t0
            emit(dict(step=step, loss=round(total.item(), 4), gnorm=round(float(gn), 3), lr=round(groups[0]['lr'], 8), epoch=round(ep, 3),
                      tok_s=round(seen / dt), loss_tok_s=round(seen_loss / dt), router_cv=round((loads.std(1) / loads.mean(1)).max().item(), 3),
                      peak_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)))
            t0, seen, seen_loss = time.time(), 0, 0
        if val is not None and (step % a.val_every == 0 or step == a.steps):
            emit(dict(step=step, val_loss=round(val_loss(model, shadow, val, c, eot), 5)))
        if step % a.save_every == 0 or step == (a.stop_step or a.steps):
            save(f'step_{step:06d}')
    pre.close(); emit(dict(event='done', step=step))


if __name__ == '__main__':
    main()
