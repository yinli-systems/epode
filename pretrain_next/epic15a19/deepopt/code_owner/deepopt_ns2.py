"""deepopt: NorMuon17.step on two CUDA streams (opt-in DEEPOPT_NS2=1).

Same per-parameter work as kf17_opt.NorMuon17.step (same kernels, same arguments, same state): _pre, orthogonalize
(Newton-Schulz), _rowsq, _scale, _upd. Parameters are dealt round-robin (largest first) onto two side streams so the
memory-bound pieces of one parameter (baddbmm input copies, normalisation, _pre/_upd) overlap the GEMMs of another; each
parameter's chain stays on one stream, so its values are bit-identical to the serial step. Both side streams wait for the
current stream before starting (gradients come from the reduce-scatter there) and the current stream waits for both at
the end (the refresh / quantisation that follows reads the updated masters). Temporaries are allocated on the side stream
that uses them, so the caching allocator never hands them to another stream while in use.
"""
import math
import numpy as np
import torch
import triton
import kf17_opt as KO

_STREAMS = []


def _streams(dev):
    if not _STREAMS:
        _STREAMS.extend([torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)])
    return _STREAMS


def _one(s, g, p, clip, w1, w2, wv):
    cd = triton.cdiv
    st = s.state[p]
    k = getattr(p, 'ns_split', 1)
    shp = p.shape
    rows, cols = shp[-2] // k, shp[-1]
    n = p.numel(); nb = n // (rows * cols); nr = nb * rows
    if 'buf' not in st:
        st['buf'] = torch.zeros_like(p, dtype=torch.bfloat16)
        st['v'] = torch.zeros(nb, rows, 1, device=p.device, dtype=torch.float32)
    buf, v, grad = st['buf'], st['v'], p.grad
    if not (grad.is_contiguous() and grad.dtype == torch.float32 and p.is_contiguous() and p.dtype == torch.float32
            and buf.is_contiguous() and v.is_contiguous()):
        raise RuntimeError('NorMuon17 needs contiguous fp32 parameters and gradients')
    u = torch.empty(n, device=p.device, dtype=torch.bfloat16)
    KO._pre[(cd(n, KO.BLOCK),)](grad, buf, u, n, clip, w1, w2, BLOCK=KO.BLOCK, num_warps=8)
    o = s.orthogonalize(u.view(nb, rows, cols))
    tr = not o.is_contiguous()
    ob = o.mT if tr else o
    if not (ob.is_contiguous() and ob.dtype == torch.bfloat16 and o.shape == (nb, rows, cols)):
        raise RuntimeError('NorMuon17: unexpected Newton-Schulz output layout')
    q = torch.empty(nr, device=p.device); d = torch.empty(nr, device=p.device); f = torch.empty(nb, device=p.device)
    KO._rowsq[(cd(nr, KO.BR),)](ob, q, nr, R=rows, C=cols, TR=tr, BR=KO.BR, BC=KO.BC, num_warps=8)
    KO._scale[(nb,)](q, v, d, f, float(cols), wv, 0.2 * math.sqrt(rows * cols), R=rows, BS=1024, num_warps=4)
    KO._upd[(cd(nr, KO.BR), cd(cols, KO.BC))](ob, p.data, d, f, nr, g['lr'], g['lr'] * g['wd'], R=rows, C=cols, TR=tr,
                                              WD=bool(g['wd']), BR=KO.BR, BC=KO.BC, num_warps=8)


@torch.no_grad()
def step2(s, clip=1.0):
    items = []
    for g in s.param_groups:
        mom, b2 = g['momentum'], g['beta2']
        w1 = float(np.float32(1 - mom)); w2 = float(np.float32(1) - np.float32(mom)); wv = float(np.float32(1 - b2))
        for p in g['params']:
            if p.grad is not None:
                items.append((g, p, w1, w2, wv))
    if not items:
        return
    dev = items[0][1].device
    cur = torch.cuda.current_stream(dev)
    ss = _streams(dev)
    for x in ss:
        x.wait_stream(cur)
    order = sorted(range(len(items)), key=lambda i: (-items[i][1].numel(), i))
    load = [0, 0]
    for i in order:
        g, p, w1, w2, wv = items[i]
        j = 0 if load[0] <= load[1] else 1
        load[j] += p.numel()
        with torch.cuda.stream(ss[j]):
            _one(s, g, p, clip, w1, w2, wv)
            # the grad view and the parameter / state tensors live on the default stream's allocations
            p.data.record_stream(ss[j]); p.grad.record_stream(ss[j])
    for x in ss:
        cur.wait_stream(x)


def install(om):
    if type(om) is not KO.NorMuon17:
        raise RuntimeError('deepopt_ns2 expects kf17_opt.NorMuon17')
    om.step = step2.__get__(om)
    return dict(event='deepopt_ns2_installed', params=sum(len(g['params']) for g in om.param_groups))
