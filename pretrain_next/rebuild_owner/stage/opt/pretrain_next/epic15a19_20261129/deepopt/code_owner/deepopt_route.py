"""deepopt: fused top-k routing + stable expert grouping for the owner MoE forward (opt-in: DEEPOPT_ROUTE=1).

Replaces, inside the MoE forward, the chain topk(scores + bias) -> argsort(flat, stable) -> histc -> pos/src/inv index
arithmetic (profile: ~0.5 ms per MoE layer and micro 12, gatherTopK alone 274 us) by three small Triton kernels:
  A  per row: top-k of (scores + bias) over E experts (k <= 4), ties broken to the lower expert index (the selection rule of
     torch.topk's radix select: everything above the k-th value, then the k-th value in index order); per row-block
     expert histograms.
  B  one program: exclusive scan of the block histograms per expert, the padded layout of the original code
     (pc = roundup(count, TILE) >= TILE, pend = cumsum(pc) with pend[-1] = Mp, pstart = pend - pc).
  C  per row-block: rank of every (token, slot) entry among the entries of the same expert in flat order p = token*k + slot
     (= its position in the stable argsort), padded row inv[p] = pstart[e] + rank, src[inv[p]] = token.
Outputs are the same tensors the original code builds (idx up to the order of tied top-k values, counts, inv, src, offsets);
the differentiable parts (gate weights gathered from scores, normalised, scattered into wp) stay in torch.
Exactness: the selected expert set, the per-expert row order and every index tensor equal the original. If two selected
experts of one token have exactly equal scores the slot order may differ from torch.topk's sort; that changes nothing
downstream (per-expert row order is by token; combine sums the k slots in FP32, wp/inv are permuted consistently).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _topk_hist(S, IDX, HIST, N, E: tl.constexpr, K: tl.constexpr, BE: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rm = rows < N
    e = tl.arange(0, BE)
    em = e < E
    v = tl.load(S + rows.to(tl.int64)[:, None] * E + e[None, :], mask=rm[:, None] & em[None, :], other=-float('inf'))
    hist = tl.zeros([BE], dtype=tl.int32)
    for j in tl.static_range(K):
        mx = tl.max(v, axis=1)
        # lowest expert index among the maxima
        cand = tl.where(v == mx[:, None], e[None, :], BE)
        sel = tl.min(cand, axis=1)
        tl.store(IDX + rows.to(tl.int64) * K + j, sel.to(tl.int64), mask=rm)
        hit = (e[None, :] == sel[:, None]) & rm[:, None]
        hist += tl.sum(hit.to(tl.int32), axis=0)
        v = tl.where(e[None, :] == sel[:, None], -float('inf'), v)
    tl.store(HIST + pid * BE + e, hist, mask=em)


@triton.jit
def _scan_cols(HIST, BOFF, COUNTS, NB, E: tl.constexpr, BE: tl.constexpr, NBP: tl.constexpr, EB: tl.constexpr):
    """Exclusive scan over row blocks of the per-block expert histograms, EB experts per program."""
    e = tl.program_id(0) * EB + tl.arange(0, EB)
    b = tl.arange(0, NBP)
    m = (b[:, None] < NB) & (e[None, :] < BE)
    h = tl.load(HIST + b[:, None] * BE + e[None, :], mask=m, other=0)
    inc = tl.cumsum(h, axis=0)
    tl.store(BOFF + b[:, None] * BE + e[None, :], inc - h, mask=m)
    tl.store(COUNTS + e, tl.sum(h, axis=0).to(tl.float32), mask=e < E)


@triton.jit
def _pad(COUNTS, PSTART, OFFS, Mp, E: tl.constexpr, TILE: tl.constexpr, BE: tl.constexpr):
    e = tl.arange(0, BE)
    em = e < E
    run = tl.load(COUNTS + e, mask=em, other=0.).to(tl.int32)
    pc = tl.maximum((run + TILE - 1) // TILE * TILE, TILE)
    pc = tl.where(em, pc, 0)
    pend = tl.cumsum(pc, axis=0)
    pend = tl.where(e == E - 1, Mp, pend)
    pst = pend - pc
    tl.store(PSTART + e, pst, mask=em)
    tl.store(OFFS + e, pend, mask=em)


@triton.jit
def _place(IDX, BOFF, PSTART, INV, SRC, N, E: tl.constexpr, K: tl.constexpr, BE: tl.constexpr, BR: tl.constexpr,
           BPK: tl.constexpr):
    pid = tl.program_id(0)
    ar = tl.arange(0, BPK)
    p = pid * BR * K + ar                                         # flat entries of this row block, in flat order
    pm = (ar < BR * K) & (p < N * K)
    ex = tl.load(IDX + p, mask=pm, other=0).to(tl.int32)
    e = tl.arange(0, BE)
    onehot = ((ex[:, None] == e[None, :]) & pm[:, None]).to(tl.int32)
    incl = tl.cumsum(onehot, axis=0)                              # entries of the same expert up to and including p
    rank = tl.sum((incl - onehot) * onehot, axis=1)               # exclusive rank inside the block
    boff = tl.load(BOFF + pid * BE + ex, mask=pm, other=0)
    pst = tl.load(PSTART + ex, mask=pm, other=0)
    row = pst + boff + rank
    tl.store(INV + p, row.to(tl.int64), mask=pm)
    tl.store(SRC + row.to(tl.int64), (p // K).to(tl.int64), mask=pm)


BR_A, BR_C = 128, 128


def route_impl(sb, k, tile):
    """sb (N, E) fp32 = scores + bias. Returns idx (N,k) int64, counts (E,) fp32, inv (N*k,) int64, src (Mp,) int64,
    offsets (E,) int32."""
    N, E = sb.shape
    BE = triton.next_power_of_2(E)
    Mp = N * k + tile * E
    nb = triton.cdiv(N, BR_C)
    if BR_C % BR_A:
        raise ValueError('block sizes')
    idx = torch.empty((N, k), device=sb.device, dtype=torch.int64)
    hist_a = torch.empty((triton.cdiv(N, BR_A), BE), device=sb.device, dtype=torch.int32)
    _topk_hist[(triton.cdiv(N, BR_A),)](sb, idx, hist_a, N, E=E, K=k, BE=BE, BR=BR_A, num_warps=8)
    hist = hist_a.view(nb, BR_C // BR_A, BE).sum(1, dtype=torch.int32) if BR_C != BR_A else hist_a
    boff = torch.empty((nb, BE), device=sb.device, dtype=torch.int32)
    counts = torch.empty((E,), device=sb.device, dtype=torch.float32)
    pstart = torch.empty((E,), device=sb.device, dtype=torch.int32)
    offs = torch.empty((E,), device=sb.device, dtype=torch.int32)
    EB = 8
    _scan_cols[(BE // EB,)](hist.contiguous(), boff, counts, nb, E=E, BE=BE, NBP=triton.next_power_of_2(nb), EB=EB, num_warps=4)
    _pad[(1,)](counts, pstart, offs, Mp, E=E, TILE=tile, BE=BE, num_warps=4)
    inv = torch.empty((N * k,), device=sb.device, dtype=torch.int64)
    src = torch.full((Mp,), N, device=sb.device, dtype=torch.int64)
    _place[(nb,)](idx, boff, pstart, inv, src, N, E=E, K=k, BE=BE, BR=BR_C, BPK=triton.next_power_of_2(BR_C * k), num_warps=8)
    return idx, counts, inv, src, offs


@torch.library.custom_op('deepopt::route', mutates_args=())
def route(sb: torch.Tensor, k: int, tile: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return route_impl(sb.contiguous(), k, tile)


@route.register_fake
def _(sb, k, tile):
    N, E = sb.shape
    return (sb.new_empty((N, k), dtype=torch.int64), sb.new_empty((E,), dtype=torch.float32),
            sb.new_empty((N * k,), dtype=torch.int64), sb.new_empty((N * k + tile * E,), dtype=torch.int64),
            sb.new_empty((E,), dtype=torch.int32))


def reference(sb, k, tile):
    """The original torch chain (owner_cache_backend_generic._cached_moe_forward) for the unit test."""
    N, E = sb.shape
    idx = torch.topk(sb, k, dim=-1).indices
    flat = idx.reshape(-1); order = torch.argsort(flat, stable=True)
    counts = torch.histc(flat.float(), bins=E, min=0, max=E - 1); ci = counts.to(torch.int64)
    pc = ((ci + tile - 1) // tile * tile).clamp(min=tile)
    Mp = N * k + tile * E; pend = pc.cumsum(0); pend[-1:].fill_(Mp); pstart = pend - pc
    e_sorted = flat[order]
    pos = pstart[e_sorted] + torch.arange(N * k, device=sb.device) - (ci.cumsum(0) - ci)[e_sorted]
    src = torch.full((Mp,), N, dtype=torch.int64, device=sb.device).index_copy_(0, pos, order // k)
    inv = torch.empty_like(pos).scatter_(0, order, pos)
    return idx, counts, inv, src, pend.to(torch.int32)
