#!/usr/bin/env python3
"""deepopt: deepopt_route vs the original torch chain. Exact comparison of the selected expert sets, counts, inv, src, offsets
(and idx itself, slot order included where the top-k values are distinct) on random, tie-heavy and skewed inputs; timing of the
compiled original chain vs the Triton route (fwd only; the chain has no backward). One GPU."""
import json, sys
import torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_route as R

torch.manual_seed(1)
E, k, T = 80, 2, 128
res = {}


def case(name, sb):
    a = R.reference(sb, k, T); b = R.route(sb, k, T)
    idx_a, idx_b = a[0], b[0]
    same_set = torch.equal(idx_a.sort(-1).values, idx_b.sort(-1).values)
    vals = sb.gather(-1, idx_a)
    distinct = vals[:, 0] != vals[:, 1]
    same_order_distinct = torch.equal(idx_a[distinct], idx_b[distinct])
    out = dict(rows=sb.shape[0], same_selected_set=bool(same_set), same_idx_order_where_distinct=bool(same_order_distinct),
               tied_top2_rows=int((~distinct).sum()), counts=bool(torch.equal(a[1], b[1])), offsets=bool(torch.equal(a[4], b[4])),
               src=bool(torch.equal(a[3], b[3])))
    # inv is a function of the slot order: compare through the (token, expert) -> row map
    rows_a = torch.full((sb.shape[0], E), -1, dtype=torch.int64, device=sb.device)
    rows_b = rows_a.clone()
    tok = torch.arange(sb.shape[0], device=sb.device).repeat_interleave(k)
    rows_a[tok, idx_a.reshape(-1)] = a[2]; rows_b[tok, idx_b.reshape(-1)] = b[2]
    out['inv_by_token_expert'] = bool(torch.equal(rows_a, rows_b))
    out['inv_exact'] = bool(torch.equal(a[2], b[2]))
    res[name] = out


for N in (49152, 32768):
    s = torch.sigmoid(torch.randn(N, E, device='cuda')) + torch.randn(E, device='cuda') * 0.01
    case(f'random_N{N}', s.contiguous())
    q = (torch.rand(N, E, device='cuda') * 16).floor() / 16                 # many exact ties
    case(f'ties_N{N}', q.contiguous())
    sk = torch.sigmoid(torch.randn(N, E, device='cuda')); sk[:, :5] += 2.0; sk[:, 70:] -= 5.0   # skewed, empty experts
    case(f'skewed_N{N}', sk.contiguous())

N = 49152
s = (torch.sigmoid(torch.randn(N, E, device='cuda')) + torch.randn(E, device='cuda') * 0.01).contiguous()
cref = torch.compile(R.reference, dynamic=False)
def t(fn, n=30):
    for _ in range(5): fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return round(ts[len(ts) // 2], 1)
res['timing_us_N49152'] = dict(compiled_reference=t(lambda: cref(s, k, T)), eager_reference=t(lambda: R.reference(s, k, T)),
                               route=t(lambda: R.route(s, k, T)), compiled_reference_again=t(lambda: cref(s, k, T)))
res['all_exact'] = all(v['same_selected_set'] and v['same_idx_order_where_distinct'] and v['counts'] and v['offsets'] and v['src']
                       and v['inv_by_token_expert'] for kk, v in res.items() if isinstance(v, dict) and 'src' in v)
print(json.dumps(res, indent=1))
