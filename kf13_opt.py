"""NorMuon with cautious weight decay, for the v13 text run.

After Newton-Schulz, each row is normalized by a running second moment, then the update is rescaled to RMS 0.2 so it matches AdamW's scale.
Decay applies only where the update already moves a weight toward zero: plain decay shrank the trunk 12% in v12 and gradient norm tripled.
"""
import torch


class NorMuon(torch.optim.Optimizer):
    def __init__(s, params, lr, momentum=0.95, beta2=0.95, wd=0.1, orthogonalize=None):
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, wd=wd))
        s.orthogonalize = orthogonalize

    def load_state_dict(s, state_dict):
        super().load_state_dict(state_dict)      # casts every state tensor to the parameter dtype
        for st in s.state.values():
            st['buf'] = st['buf'].bfloat16()

    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = s.state[p]
                k = getattr(p, 'ns_split', 1)
                shp = p.shape
                rows, cols = shp[-2] // k, shp[-1]
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st['v'] = torch.zeros(p.numel() // (rows * cols), rows, 1, device=p.device, dtype=torch.float32)
                buf = st['buf']
                buf.lerp_(p.grad.bfloat16(), 1 - g['momentum'])
                u = p.grad.bfloat16().lerp_(buf, g['momentum'])
                o = s.orthogonalize(u.reshape(-1, rows, cols)).float()
                st['v'].lerp_(o.square().mean(-1, keepdim=True), 1 - g['beta2'])
                o = o / (st['v'].sqrt() + 1e-8)
                o = o * (0.2 * (rows * cols) ** .5 / (o.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8))
                o = o.reshape(shp)
                if g['wd']:
                    p.sub_(p * (o * p > 0), alpha=g['lr'] * g['wd'])
                p.add_(o.to(p.dtype), alpha=-g['lr'])
