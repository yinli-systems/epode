"""Video model post-training on one node (DDP over the node's GPUs): long-context extension and SFT.

    torchrun --nproc_per_node 4 video_model_post.py --mode lc  --init CKPT --out DIR --seq 32768 --rope_theta_global 1e6 \
        --long PACK/long.bin --short REEL[,REEL...] --long_frac 0.4 --tokens 4e9 --lr 5e-5
    torchrun --nproc_per_node 4 video_model_post.py --mode sft --init CKPT --out DIR --seq 32768 --sft PACK --epochs 2 --lr 2e-5

Same model, optimizers (Muon + AdamW) and MoE bias balancing as pretraining (keyframe_train_take5_v4.py), without DiLoCo.
- lc:  each micro-batch row is a seq + 1 window of the long-document stream (post_pack.py lc) with probability
       long_frac, else of the short pretraining reels (replay keeps short-context skills). Every rank draws the same
       choice per micro-batch, so the two stream positions are plain counters (exact resume). Global layers get the
       larger RoPE base (--rope_theta_global, video_model_rope.py); windowed layers keep theirs.
- sft: packed conversation rows (post_pack.py sft); loss only on assistant tokens, averaged over the step's target
       tokens across all ranks (each target token weighs the same however the rows are packed). Epoch order is a
       seeded permutation of the rows.
- LR: linear warmup, flat, linear decay to 0 over the last --decay_frac of the steps. Fresh optimizer state at --init.
- Activation checkpointing on --ckpt_layers blocks (all 24 by default; needed from 32k up with micro-batch 1).
- Checkpoints: OUT/post_sNNNNNN.pt (model + optimizers + data position + rope; last two kept), OUT/final.pt at the end
  ({"model", "rope", "cfg"}; unibench / eval_long read the rope entry).
"""
import os, sys, math, time, glob, json, argparse, contextlib, datetime
import numpy as np
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import keyframe_train_take5_v4 as K
from video_model_runtime import atomic_save
from video_model_rope import apply_rope_meta, load_weights
from dataclasses import asdict


class Stream:
    """Concatenation of uint32 token files read as one stream; window(i) = tokens [i*T, i*T + T + 1)."""
    def __init__(s, files, T, offset_frac=0.0):
        s.m = [np.memmap(f, dtype=np.uint32, mode="r") for f in files]
        s.ends = np.cumsum([len(x) for x in s.m])
        s.T = T
        s.n = int((s.ends[-1] - 1) // T)
        assert s.n > 0
        s.offset = int(s.n * offset_frac) % s.n

    def window(s, i):
        lo = ((i + s.offset) % s.n) * s.T; hi = lo + s.T + 1
        out, j = [], int(np.searchsorted(s.ends, lo, side="right"))
        while lo < hi:
            start = 0 if j == 0 else int(s.ends[j - 1])
            take = min(hi, int(s.ends[j])) - lo
            out.append(s.m[j][lo - start:lo - start + take]); lo += take; j += 1
        return np.concatenate(out).astype(np.int64)


def reel_files(spec):
    fs = []
    for r in filter(None, spec.split(",")):
        if os.path.isdir(r):   # a reel (<r>/shards/) or a directory of reel files (e.g. <reel>/held/)
            fs += sorted(glob.glob(f"{r}/shards/reel_*.bin")) or sorted(glob.glob(f"{r}/reel_*.bin"))
        else:
            fs += sorted(glob.glob(r))
    assert fs, f"no token files in {spec}"
    return fs


class LCData:
    def __init__(s, a, rank, world):
        s.long, s.short = Stream([a.long], a.seq, a.long_start_frac), Stream(reel_files(a.short), a.seq)
        s.frac, s.rank, s.world = a.long_frac, rank, world
        s.st = dict(micro=0, nl=0, ns=0)

    def next(s, B):
        rows, w = [], []
        for _ in range(B):
            u = np.random.default_rng([20261102, s.st["micro"]]).random()   # same draw on every rank
            s.st["micro"] += 1
            if u < s.frac:
                rows.append(s.long.window(s.st["nl"] * s.world + s.rank)); s.st["nl"] += 1
            else:
                rows.append(s.short.window(s.st["ns"] * s.world + s.rank)); s.st["ns"] += 1
        r = torch.from_numpy(np.stack(rows))
        return r[:, :-1], r[:, 1:], None

    def state(s):
        return dict(s.st)

    def load(s, st):
        s.st.update(st)


class SFTData:
    def __init__(s, a, rank, world):
        meta = json.load(open(f"{a.sft}/meta.json"))
        assert meta["seq"] == a.seq, (meta["seq"], a.seq)
        L = a.seq + 1
        s.rows = np.memmap(f"{a.sft}/rows.bin", dtype=np.uint32, mode="r").reshape(-1, L)
        s.mask = np.memmap(f"{a.sft}/mask.bin", dtype=np.uint8, mode="r").reshape(-1, L)
        s.rank, s.world, s.st = rank, world, dict(i=0)

    def order(s, epoch):
        return np.random.default_rng([20261102, epoch]).permutation(len(s.rows))

    def next(s, B):
        n = len(s.rows); idx = []
        for _ in range(B):
            g = s.st["i"] * s.world + s.rank; s.st["i"] += 1
            if not hasattr(s, "_ep") or s._ep != g // n:
                s._ep, s._perm = g // n, s.order(g // n)
            idx.append(s._perm[g % n])
        idx = np.sort(np.asarray(idx))
        r = torch.from_numpy(s.rows[idx].astype(np.int64)); m = torch.from_numpy(s.mask[idx].astype(np.float32))
        return r[:, :-1], r[:, 1:], m[:, 1:]

    def state(s):
        return dict(s.st)

    def load(s, st):
        s.st.update(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("lc", "sft"), required=True)
    ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=32768); ap.add_argument("--rope_theta_global", type=float, default=0)
    ap.add_argument("--long", default=""); ap.add_argument("--short", default=""); ap.add_argument("--long_frac", type=float, default=0.4)
    ap.add_argument("--sft", default=""); ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--tokens", type=float, default=0)            # lc: training tokens (sft: from --epochs)
    ap.add_argument("--micro_bs", type=int, default=1); ap.add_argument("--accum", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--emb_lr", type=float, default=0)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--decay_frac", type=float, default=0.3)
    ap.add_argument("--ckpt_layers", type=int, default=24); ap.add_argument("--ckpt_every", type=int, default=200)
    ap.add_argument("--max_steps", type=int, default=0)           # stop early (smoke tests); the schedule is unchanged
    ap.add_argument("--ce_backend", choices=("baseline", "pregrad", "pregrad_triton"), default="baseline")
    ap.add_argument("--ce_chunk", type=int, default=1024)
    ap.add_argument("--route_kernels", action="store_true")
    ap.add_argument("--route_tiled", action="store_true")
    ap.add_argument("--cross_doc_attention", action="store_true")
    ap.add_argument("--long_start_frac", type=float, default=0.0)
    ap.add_argument("--bench_no_save", action="store_true")
    a = ap.parse_args()
    assert 0.0 <= a.long_start_frac < 1.0
    assert not a.bench_no_save or a.max_steps > 0
    assert a.mode != "sft" or a.ce_backend == "baseline", "optimized CE does not support ignore_index=-100"
    K.PERF.update(ce_backend=a.ce_backend, ce_chunk=a.ce_chunk, route_kernels=a.route_kernels)
    if a.route_tiled:
        assert a.route_kernels
        from video_model_route_kernels import ROUTE_TILE
        ROUTE_TILE["on"] = True

    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    lead = rank == 0
    os.makedirs(a.out, exist_ok=True)
    logf = open(f"{a.out}/log.jsonl", "a") if lead else None

    def emit(d):
        if lead:
            d = dict(time=round(time.time(), 1), **d); logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)

    c = K.Cfg(); c.seq = a.seq
    model = K.Model(c)
    rope = load_weights(model, a.init)
    if a.rope_theta_global:
        rope = dict(rope, theta_global=a.rope_theta_global)
    rope.pop("yarn_factor", None); rope.pop("yarn_orig", None)   # YaRN is an inference-time setting, never trained on
    model = apply_rope_meta(model.cuda(), rope, a.seq)
    for b in model.blocks:
        b.compile(dynamic=False)
    moes = [b.ffn for b in model.blocks if b.is_moe]
    cross_doc_cache = {}

    def masks_for(x):
        if not a.cross_doc_attention:
            return K.make_masks(x, c)
        B, T = x.shape
        key = (B, T, x.device.index)
        if key not in cross_doc_cache:
            from torch.nn.attention.flex_attention import create_block_mask
            device = x.device
            def full(b, h, q, kv):
                return q >= kv
            def local(b, h, q, kv):
                return (q >= kv) & (q - kv < c.window)
            cross_doc_cache[key] = (
                create_block_mask(local, B, None, T, T, device=device, _compile=True),
                create_block_mask(full, B, None, T, T, device=device, _compile=True),
            )
        return cross_doc_cache[key]

    data = (LCData if a.mode == "lc" else SFTData)(a, rank, world)
    tok_step = world * a.micro_bs * a.accum * a.seq
    if a.mode == "sft":
        total = int(math.ceil(a.epochs * len(data.rows) / (world * a.micro_bs * a.accum)))
    else:
        total = int(math.ceil(a.tokens / tok_step))
    decay_start = int(total * (1 - a.decay_frac))

    muon_p, adam_p, adam_nowd = [], [], []
    for n, p in model.named_parameters():
        if n.startswith(("emb", "head")):
            continue
        (muon_p if p.dim() >= 2 and not n.endswith("router") else adam_p if p.dim() >= 2 else adam_nowd).append(p)
    opt_muon = K.Muon(muon_p, lr=a.lr)
    opt_adam = torch.optim.AdamW([
        dict(params=[model.emb.weight], lr=a.emb_lr or a.lr, weight_decay=0.0),
        dict(params=[model.head.weight], lr=a.lr, weight_decay=0.1),
        dict(params=adam_p, lr=a.lr * 0.1, weight_decay=0.0),
        dict(params=adam_nowd, lr=a.lr, weight_decay=0.0),
    ], betas=(0.9, 0.95), eps=1e-10, fused=True)
    groups = opt_muon.param_groups + opt_adam.param_groups
    for g in groups:
        g["base_lr"] = g["lr"]

    step = 0
    ck = sorted(glob.glob(f"{a.out}/post_s*.pt"))
    if ck:
        sd = torch.load(ck[-1], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(sd["model"]); opt_muon.load_state_dict(sd["opt_muon"]); opt_adam.load_state_dict(sd["opt_adam"])
        data.load(sd["data"]); step = sd["step"]
        del sd
        emit(dict(event="resume", ckpt=os.path.basename(ck[-1]), step=step))
    ddp = DDP(model, gradient_as_bucket_view=True, broadcast_buffers=False)
    emit(dict(event="start", mode=a.mode, init=a.init, seq=a.seq, rope=rope, total_steps=total, tok_per_step=tok_step,
              decay_start=decay_start, world=world, args=vars(a)))

    last_saved_step = [-1]
    def save(final=False):
        torch.cuda.synchronize()
        if lead:
            if final:
                atomic_save(dict(model=model.state_dict(), rope=rope, cfg=asdict(c), step=step, mode=a.mode), f"{a.out}/final.pt")
            else:
                atomic_save(dict(model=model.state_dict(), opt_muon=opt_muon.state_dict(), opt_adam=opt_adam.state_dict(),
                                 data=data.state(), step=step, rope=rope, cfg=asdict(c)), f"{a.out}/post_s{step:06d}.pt")
                for f in sorted(glob.glob(f"{a.out}/post_s*.pt"))[:-2]:
                    os.remove(f)
        dist.barrier()
        if not final:
            last_saved_step[0] = step

    t0, tok0 = time.time(), 0
    while step < total and not (a.max_steps and step >= a.max_steps):
        f = min(1.0, (step + 1) / a.warmup) * (1.0 if step < decay_start else max(0.0, (total - step) / max(1, total - decay_start)))
        for g in groups:
            g["lr"] = g["base_lr"] * f
        for g in opt_muon.param_groups:
            g["momentum"] = 0.95
        batches = [data.next(a.micro_bs) for _ in range(a.accum)]
        if a.mode == "sft":   # step-level normalization: total target tokens of this step over all ranks
            n_tgt = torch.tensor([float(sum(m.sum() for _, _, m in batches))], device="cuda")
            dist.all_reduce(n_tgt)
            denom = n_tgt.item()
        else:
            denom = float(world * a.micro_bs * a.accum * a.seq)
        loss_sum = torch.zeros((), device="cuda")
        for mi, (x, y, m) in enumerate(batches):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if m is not None:
                y = torch.where(m.cuda() > 0, y, torch.full_like(y, -100))   # ignored by the CE (ignore_index -100)
            masks = masks_for(x)
            with (contextlib.nullcontext() if mi == a.accum - 1 else ddp.no_sync()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, aux = ddp(x, y, masks, ckpt_layers=a.ckpt_layers)   # loss = sum over targets / all positions
                s = loss * x.numel()
                ((s * world / denom) + aux / a.accum).backward()            # DDP averages over ranks
            loss_sum += s.detach()
        dist.all_reduce(loss_sum)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            opt_muon.zero_grad(set_to_none=True); opt_adam.zero_grad(set_to_none=True)
            for mo in moes:
                mo.load.zero_()
            emit(dict(event="skipped non-finite step", step=step)); step += 1
            continue
        opt_muon.step(); opt_adam.step()
        opt_muon.zero_grad(set_to_none=True); opt_adam.zero_grad(set_to_none=True)
        with torch.no_grad():
            loads = torch.stack([mo.load for mo in moes]); dist.all_reduce(loads)
            imb = (loads.max(1).values / loads.mean(1)).mean()
            for mo, l in zip(moes, loads):
                mo.bias.add_(2e-3 * torch.sign(l.mean() - l)); mo.bias.sub_(mo.bias.mean()); mo.load.zero_()
        step += 1; tok0 += tok_step
        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            emit(dict(step=step, loss=round(loss_sum.item() / denom, 4), gnorm=round(gn.item(), 3), lr=round(groups[0]["lr"], 8),
                      tok_s=round(tok0 / dt), imbalance=round(imb.item(), 3), **({"target_tokens": int(denom)} if a.mode == "sft" else data.state())))
            t0, tok0 = time.time(), 0
        if step % a.ckpt_every == 0:
            save()
    if a.bench_no_save:
        emit(dict(event="bench_done", step=step, peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
    else:
        if last_saved_step[0] != step:
            save()
        if step >= total:
            save(final=True)
            emit(dict(event="done", step=step))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
