"""Exact data parallelism over the GPUs of one pod with sharded fp32 masters and optimizer state (ZeRO-1 + master sharding).

Why: the 15.6B flagship needs 12 bytes per parameter on one B300 (fp32 master 4 + fp32 grad 4 + bf16 working copy 2 +
bf16 NorMuon momentum 2 = ~187 GB), which leaves room only for micro 4; micro 8 is 7.6% faster (half-depth probe,
pretrain_next/bench/RESULTS_zh.md). With W GPUs each block matrix (the Muon group, ~99% of the parameters) is owned by
one GPU, which alone keeps its fp32 master and momentum: per GPU that saves (4 + 2) * (W - 1) / W bytes per parameter
(2 GPUs: ~47 GB). The fp32 gradient buffer stays full (accumulation exactly as before).

Exactness: every GPU runs the same model on its share of the SAME micro-batch stream a single GPU would see (micro i goes
to GPU i % W), bf16 gradients are accumulated into fp32 exactly as K.Shadow does, then summed across GPUs once per
optimizer step (fp32 NCCL reduce to the owner; all-reduce for the small replicated parameters). Only the summation
order of the fp32 accumulation differs from one GPU. The owner updates its matrices; the updated bf16 working copies are
broadcast to the other GPUs before the next forward. Embedding / head, router, norms and lambdas stay replicated and are
updated identically on every GPU (same reduced gradients, same AdamW).

Interface (used by train_text13_pair.py):
    rank, world = init()                                  # torchrun env; (0, 1) without it
    sh = PairShadow(model, muon_params, rank, world)      # instead of K.Shadow(model)
    om = NorMuon17([p for p in muon_params if sh.owns(p)])
    sh.release_foreign_masters()                          # after the optimizer exists and any checkpoint was loaded
    with sh.on(train=True): ... backward ...              # syncs working copies once per optimizer step
    sh.reduce_grads(); gn = sh.grad_norm()                # after the micro-batch loop
    om.step(...); oa.step(); sh.stepped()
"""
import contextlib
import os

import torch
import torch.distributed as dist
from torch import nn

import keyframe_train_take5_v4 as K


def init():
    if int(os.environ.get('WORLD_SIZE', '1')) <= 1:
        return 0, 1
    rank = int(os.environ['RANK']); local = int(os.environ.get('LOCAL_RANK', rank))
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', device_id=torch.device('cuda', local))
    return rank, dist.get_world_size()


def assign_owners(params, world):
    """Greedy balance by element count, largest first (deterministic: ties by index)."""
    load, owner = [0] * world, {}
    for i in sorted(range(len(params)), key=lambda i: (-params[i].numel(), i)):
        r = min(range(world), key=lambda r: (load[r], r))
        owner[i] = r; load[r] += params[i].numel()
    return owner, load


class PairShadow(K.Shadow):
    """K.Shadow with (a) one flat bf16 buffer for the working copies, ordered by owner, (b) the fp32 gradient buffer ordered
    by owner then replicated, (c) owner-only master refresh + broadcast, (d) gradient reduction across GPUs."""

    def __init__(s, model, sharded, rank, world):
        s.rank, s.world = rank, world
        owner, s.load = assign_owners(sharded, world)
        s.owner = {id(sharded[i]): r for i, r in owner.items()}
        rep = world                                                     # "owner" index of replicated tensors
        slots = [(mod, n, p) for mod in model.blocks.modules() for n, p in list(mod._parameters.items())
                 if p is not None and p.dim() >= 2 and n != 'router']
        slots.sort(key=lambda t: s.owner.get(id(t[2]), rep))           # stable: original order inside each owner
        dev = slots[0][2].device
        s.sflat = torch.empty(sum(p.numel() for _, _, p in slots), dtype=torch.bfloat16, device=dev)
        s.slots, s.refresh, s.sranges = [], [], [None] * world
        o = 0
        for mod, n, p in slots:
            r = s.owner.get(id(p), rep)
            sh = nn.Parameter(s.sflat[o:o + p.numel()].view_as(p), requires_grad=p.requires_grad)
            if r < world:
                a = s.sranges[r]; s.sranges[r] = (o if a is None else a[0], o + p.numel())
            if p.requires_grad:
                sh.register_post_accumulate_grad_hook(s._hook(p))
                s.refresh.append((p, sh, r))
            else:
                with torch.no_grad():
                    sh.copy_(p)
            s.slots.append((mod, n, p, sh)); o += p.numel()
        allp = [p for p in model.parameters() if p.requires_grad]
        allp.sort(key=lambda p: s.owner.get(id(p), rep))
        s.params = allp
        assert all(p.dtype == torch.float32 for p in s.params)
        s.granges, o = [], 0
        for r in range(world + 1):
            n_ = sum(p.numel() for p in allp if s.owner.get(id(p), rep) == r)
            s.granges.append((o, o + n_)); o += n_
        s.flat = None
        s.active = False
        s.version, s.synced = 0, -1

    def owns(s, p):
        return s.owner.get(id(p), s.rank) == s.rank

    def release_foreign_masters(s):
        """Matrices owned by another GPU: the fp32 master becomes a 4-byte expanded placeholder (never read)."""
        freed = 0
        for p, sh, r in s.refresh:
            if r < s.world and r != s.rank:
                freed += p.numel() * 4
                p.data = torch.zeros(1, dtype=p.dtype, device=p.device).expand(p.shape)
        torch.cuda.empty_cache()
        return freed

    def attach(s):
        """Zero the fp32 gradient buffer and (re)attach every parameter's .grad as its view (optimizers on other GPUs
        never clear the grads of matrices they do not own, so the base-class pointer test is not enough)."""
        if s.flat is None:
            s.flat = torch.zeros(sum(p.numel() for p in s.params), device=s.params[0].device)
        else:
            s.flat.zero_()
        o = 0
        for p in s.params:
            if p.grad is None or p.grad.data_ptr() != s.flat[o:].data_ptr():
                p.grad = s.flat[o:o + p.numel()].view(p.shape)
            o += p.numel()

    def sync_working_copies(s):
        if s.synced == s.version:
            return
        with torch.no_grad():
            mine = [(p, sh) for p, sh, r in s.refresh if r == s.rank or r >= s.world]
            if mine:
                torch._foreach_copy_([sh for _, sh in mine], [p for p, _ in mine])
            if s.world > 1:
                for r in range(s.world):
                    if s.sranges[r] is not None:
                        a, b = s.sranges[r]
                        dist.broadcast(s.sflat[a:b], src=r)
        s.synced = s.version

    @contextlib.contextmanager
    def on(s, train=False):
        if s.active:
            yield
            return
        s.sync_working_copies()
        if train:
            s.attach()
        for mod, n, p, sh in s.slots:
            mod._parameters[n] = sh
        s.active = True
        try:
            yield
        finally:
            for mod, n, p, sh in s.slots:
                mod._parameters[n] = p
            s.active = False

    def reduce_grads(s):
        """Sum the fp32 gradients across GPUs: each owned range to its owner, the replicated range to everyone."""
        if s.world == 1:
            return
        for r in range(s.world):
            a, b = s.granges[r]
            if b > a:
                dist.reduce(s.flat[a:b], dst=r, op=dist.ReduceOp.SUM)
        a, b = s.granges[s.world]
        if b > a:
            dist.all_reduce(s.flat[a:b], op=dist.ReduceOp.SUM)

    def grad_norm(s):
        """Global L2 norm of all gradients after reduce_grads (owned range here + replicated range counted once)."""
        a, b = s.granges[s.rank]
        sq = torch.linalg.vector_norm(s.flat[a:b]).square() if b > a else torch.zeros((), device=s.flat.device)
        if s.rank == 0:
            a, b = s.granges[s.world]
            if b > a:
                sq = sq + torch.linalg.vector_norm(s.flat[a:b]).square()
        if s.world > 1:
            dist.all_reduce(sq, op=dist.ReduceOp.SUM)
        return sq.sqrt()

    def stepped(s):
        s.version += 1

    def owned_state(s, model):
        """Checkpoint shard: fp32 masters this GPU owns (+ replicated ones on rank 0), keyed like model.state_dict()."""
        names = {id(p): n for n, p in model.named_parameters()}
        keep = {id(p) for p in s.params if s.owns(p) and (id(p) in s.owner or s.rank == 0)}
        sd = {}
        for n, t in model.state_dict(keep_vars=True).items():
            if isinstance(t, nn.Parameter) and id(t) in names:
                if id(t) in keep:
                    sd[n] = t.detach()
            elif s.rank == 0:
                sd[n] = t                                               # buffers (MoE balancing biases, ...) from rank 0
        return sd
