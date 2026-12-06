#!/usr/bin/env python3
"""CPU test of pair_shard.PairShadow (2 processes, gloo): sharded masters + reduced gradients give the same training
trajectory as one process with K.Shadow over the same micro-batch stream.

The model mimics the trainer: blocks of bf16-shadowed matrices (Muon group, sharded) + replicated vectors and an embedding
(AdamW group). Optimizer: SGD with momentum for the matrices (stands in for NorMuon: per-matrix state), AdamW for the rest.
Also checks: foreign masters are released (4-byte placeholders), owner ranges balanced, the global grad norm equals the
single-process norm, and every rank ends with the same bf16 working copies.
usage: test_pair_shard_cpu.py --kstub DIR_WITH_keyframe_train_take5_v4.py
"""
import argparse, os, sys, tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))


class Block(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.w1 = nn.Parameter(torch.randn(2 * d, d) * 0.05); s.w2 = nn.Parameter(torch.randn(d, 2 * d) * 0.05)
        s.n = nn.Parameter(torch.ones(d))

    def forward(s, x):
        return x + (torch.nn.functional.silu(x @ s.w1.t().to(x.dtype)) @ s.w2.t().to(x.dtype)) * s.n.to(x.dtype)


class Tiny(nn.Module):
    def __init__(s, V=50, d=16, L=5):
        super().__init__()
        s.emb = nn.Embedding(V, d); s.blocks = nn.ModuleList(Block(d) for _ in range(L))

    def forward(s, ids):
        x = s.emb(ids).bfloat16()
        for b in s.blocks:
            x = b(x)
        logits = x.float() @ s.emb.weight.t()
        return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))


def data(steps, micros, rows, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randint(0, 50, (rows, 12), generator=g) for _ in range(micros)] for _ in range(steps)]


def train(rank, world, kstub, out, steps=4, micros=4, rows=2):
    sys.path.insert(0, kstub); sys.path.insert(0, os.path.join(HERE, '..', 'code'))
    import keyframe_train_take5_v4 as K
    import pair_shard as PS
    if world > 1:
        os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29533', RANK=str(rank), WORLD_SIZE=str(world))
        dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(0)
    model = Tiny()
    muon = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith('emb')]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and not n.startswith('emb'))]
    if world > 1:
        sh = PS.PairShadow(model, muon, rank, world); mine = [p for p in muon if sh.owns(p)]
    else:
        sh = K.Shadow(model); mine = muon
    om = torch.optim.SGD(mine, lr=0.05, momentum=0.9)
    oa = torch.optim.AdamW(other, lr=1e-2, betas=(.9, .95), eps=1e-10)
    freed = sh.release_foreign_masters() if world > 1 else 0
    norms, losses = [], []
    for st, batch in enumerate(data(steps, micros, rows)):
        total = torch.zeros(())
        with sh.on(train=True):
            for i, x in enumerate(batch):
                if world > 1 and i % world != rank:
                    continue
                loss = model(x); (loss / micros).backward(); total += loss.detach() / micros
        if world > 1:
            sh.reduce_grads(); dist.all_reduce(total); gn = sh.grad_norm()
        else:
            gn = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in model.parameters() if p.grad is not None])))
        c = min(1.0, 0.5 / (float(gn) + 1e-6))                 # clip at 0.5 so that clipping is exercised
        torch._foreach_mul_([p.grad for p in (mine + other)], c)
        om.step(); oa.step(); om.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
        if world > 1:
            sh.stepped()
        norms.append(float(gn)); losses.append(float(total))
    with sh.on():                                               # final working copies (synced)
        work = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith('emb')}
    masters = {n: p.detach().clone() for n, p in model.named_parameters() if (world == 1 or sh.owns(p)) and p.stride() != (0,) * p.dim()}
    torch.save(dict(norms=norms, losses=losses, work=work, masters=masters, freed=freed,
                    load=getattr(sh, 'load', None)), f'{out}/r{rank}_w{world}.pt')
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kstub', required=True); a = ap.parse_args()
    out = tempfile.mkdtemp()
    train(0, 1, a.kstub, out)
    mp.spawn(train, args=(2, a.kstub, out), nprocs=2, join=True)
    ref = torch.load(f'{out}/r0_w1.pt'); r = [torch.load(f'{out}/r{i}_w2.pt') for i in range(2)]
    res = []
    dn = max(abs(x - y) / y for x, y in zip(ref['norms'], r[0]['norms']))
    dl = max(abs(x - y) / abs(y) for x, y in zip(ref['losses'], r[0]['losses']))     # fp32 summation order only
    res.append(('loss and grad norm per step == single process', dn < 1e-5 and dl < 1e-6, f'max rel |gn| diff {dn:.1e}, max rel |loss| diff {dl:.1e}'))
    dm = 0.
    for k in ref['masters']:
        if k in r[0]['masters'] or k in r[1]['masters']:
            v = r[0]['masters'].get(k, r[1]['masters'].get(k))
            dm = max(dm, (v - ref['masters'][k]).abs().max().item())
    covered = all(k in r[0]['masters'] or k in r[1]['masters'] for k in ref['masters'])
    res.append(('fp32 masters after 4 steps == single process (owner copy)', covered and dm < 1e-5, f'max |diff| {dm:.1e}'))
    dw = max((r[0]['work'][k] - r[1]['work'][k]).abs().max().item() for k in r[0]['work'])
    dws = max((r[0]['work'][k] - ref['work'][k]).abs().max().item() for k in ref['work'])
    res.append(('bf16 working copies identical on both ranks and == single', dw == 0 and dws <= 2 ** -7, f'rank diff {dw}, vs single {dws:.1e}'))
    res.append(('foreign masters released, ownership balanced', r[0]['freed'] > 0 and r[1]['freed'] > 0 and max(r[0]['load']) <= 1.5 * min(r[0]['load']),
                f"freed {r[0]['freed']}/{r[1]['freed']} bytes, owned elems {r[0]['load']}"))
    for n, ok, d in res:
        print(('PASS ' if ok else 'FAIL ') + n + f'  [{d}]')
    bad = [x for x in res if not x[1]]
    print(f'PAIR_SHARD_CPU {"OK" if not bad else "FAIL"}: {len(res) - len(bad)}/{len(res)}')
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
