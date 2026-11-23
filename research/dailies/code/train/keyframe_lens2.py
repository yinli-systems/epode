"""lens2: per-kernel GPU time of one Keyframe training micro-step (fwd+bwd), grouped by Inductor kernel family.
  python keyframe_lens2.py MICRO_BS [module]   (module defaults to keyframe_train_next)"""
import os, sys, time, collections, importlib, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
kt = importlib.import_module(sys.argv[2] if len(sys.argv) > 2 else "keyframe_train_next")
from torch.profiler import profile, ProfilerActivity
torch.backends.cuda.matmul.allow_tf32 = True
B = int(sys.argv[1]) if len(sys.argv) > 1 else 3
c = kt.Cfg(); m = kt.Model(c).cuda(); m.init_weights()
with torch.no_grad():
    for b in m.blocks:
        if b.is_moe: b.ffn.w2.normal_(0, 0.02); b.ffn.router.normal_(0, 0.02)
        b.attn.wo.weight.normal_(0, 0.02)
    m.head.weight.normal_(0, 0.02)
for b in m.blocks: b.compile(dynamic=False)
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.randint(0, 100000, (B, c.seq), device="cuda", generator=g); x[:, ::700] = kt.EOT
y = torch.randint(0, 100000, (B, c.seq), device="cuda", generator=g)
def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l, a = m(x, y, kt.make_masks(x, c))
    (l + a).backward()
    return l
for _ in range(3): step()
torch.cuda.synchronize(); t = time.time()
for _ in range(5): l = step()
torch.cuda.synchronize(); dt = (time.time() - t) / 5
print(f"micro-step {dt*1000:.1f} ms  {B*c.seq/dt:.0f} tok/s  mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB  loss {l.item():.4f}")
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    step(); torch.cuda.synchronize()
ev = [e for e in prof.key_averages() if e.device_time_total > 0]
tot = sum(e.device_time_total for e in ev)
print(f"total kernel time {tot/1e3:.1f} ms")
for e in sorted(ev, key=lambda e: -e.device_time_total)[:45]:
    print(f"{100*e.device_time_total/tot:5.1f}% {e.device_time_total/1e3:7.2f}ms n={e.count:4d}  {e.key[:110]}")
