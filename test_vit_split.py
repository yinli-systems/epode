#!/usr/bin/env python3
"""The ViT optimizer split must keep every parameter's Adam moments. Run where kf12_model imports."""
import copy, torch
from torch import nn
import kf12_model as KF


class Toy(nn.Module):
    def __init__(s):
        super().__init__()
        s.pos = nn.Parameter(torch.randn(4)); s.out_scale = nn.Parameter(torch.ones(()))
        s.patch = nn.Linear(3, 3); s.proj = nn.Linear(3, 2)


torch.manual_seed(0)
vt, other = Toy(), nn.Linear(2, 2)
old = torch.optim.AdamW([dict(params=list(vt.parameters()), lr=3e-4), dict(params=list(other.parameters()), lr=1e-3)])
for _ in range(3):
    old.zero_grad(); (vt.proj(vt.patch(vt.pos[:3])).sum() * vt.out_scale + other(vt.proj(vt.patch(vt.pos[:3]))).sum()).backward(); old.step()
saved = copy.deepcopy(old.state_dict())
want = {n: old.state[p]['exp_avg'].clone() for n, p in vt.named_parameters()}
head, body = KF.split_vit_params(vt)
new = torch.optim.AdamW([dict(params=head, lr=3e-4), dict(params=list(other.parameters()), lr=1e-3), dict(params=body, lr=3e-5)])
new.load_state_dict(KF.split_saved_vit_group(saved, vt))
for n, p in vt.named_parameters():
    assert torch.equal(new.state[p]['exp_avg'], want[n]), n
assert len(new.param_groups) == 3 and len(new.param_groups[2]['params']) == len(body)
assert {id(p) for p in head} == {id(vt.out_scale), id(vt.proj.weight), id(vt.proj.bias)}
print('PASS vit optimizer split keeps state; head', len(head), 'body', len(body))
