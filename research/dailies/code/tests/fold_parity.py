"""Parity of the gate-weight fold: MoE layer from keyframe_train_next (old) vs keyframe_train_fold (new), same weights."""
import sys, torch
sys.path.insert(0, "/root/keyframe")
import keyframe_train_next as old, keyframe_train_fold as new
torch.manual_seed(0)
c = old.Cfg()
mo = old.MoE(c).cuda()
with torch.no_grad():
    mo.router.normal_(0, 0.02); mo.w13.normal_(0, 0.02); mo.w2.normal_(0, 0.02); mo.bias.normal_(0, 0.01)
    for p in mo.shared.parameters(): p.normal_(0, 0.02)
mn = new.MoE(c).cuda(); mn.load_state_dict(mo.state_dict())
x = torch.randn(3, 4096, c.d, device="cuda", dtype=torch.bfloat16)
def run(m):
    m = torch.compile(m, dynamic=False)
    xx = x.clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, aux = m(xx)
    (y.float().pow(2).mean() + aux).backward()
    return [y.detach(), xx.grad] + [p.grad.clone() for p in m.parameters()]
a, b = run(mo), run(mn)
for i, (u, v) in enumerate(zip(a, b)):
    print(i, tuple(u.shape), "rel", round(((u.float() - v.float()).norm() / v.float().norm().clamp(min=1e-30)).item(), 5))
