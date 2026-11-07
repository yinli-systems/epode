#!/usr/bin/env python3
"""Per-kernel GPU time of one MoE layer forward+backward at the training micro-batch (32 x 4096 tokens), original vs quack.
usage: prof_moe14.py [orig|quack] [tokens]
"""
import collections, json, sys
import torch
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
import kf12_model  # noqa: F401

MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32 * 4096
backend.configure_performance(True)
c = K.Cfg()
for k, v in json.load(open('/opt/keyframe-v12-20261106/kf14_A_cfg.json')).items():
    setattr(c, k, v)
if MODE == 'quack':
    import moe_quack14
    moe_quack14.install()
torch.manual_seed(0)
m = K.MoE(c).cuda()
with torch.no_grad():
    m.router.normal_(0, .02); m.w13.normal_(0, .02); m.w2.normal_(0, .02)
    m.shared.w13.weight.normal_(0, .02); m.shared.w2.weight.normal_(0, .02)
fwd = torch.compile(m.forward, dynamic=False) if MODE == 'orig' else m.forward
x = torch.randn(N, c.d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(N, c.d, device='cuda', dtype=torch.bfloat16)


def step():
    x.grad = None
    for p in m.parameters():
        p.grad = None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y, aux = fwd(x)
    (y.float() * g).sum().backward()


for _ in range(4):
    step()
torch.cuda.synchronize()
s, e = torch.cuda.Event(True), torch.cuda.Event(True)
s.record()
for _ in range(10):
    step()
e.record(); torch.cuda.synchronize()
print(f'MODE {MODE} N {N}  fwd+bwd {s.elapsed_time(e) / 10:.2f} ms')
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        step()
    torch.cuda.synchronize()
agg = collections.Counter()
for ev in prof.events():
    if ev.device_type == torch.autograd.DeviceType.CUDA:
        agg[ev.name[:90]] += ev.device_time_total if hasattr(ev, 'device_time_total') else ev.cuda_time_total
tot = sum(agg.values())
for n, t in agg.most_common(22):
    print(f'{t / 3e3:7.3f} ms {t / tot * 100:5.1f}%  {n}')
