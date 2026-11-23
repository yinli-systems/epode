"""Opt-in Keyframe kernels. Baseline remains selectable for controlled A/B tests."""
import torch
import torch.nn.functional as F


@torch.compile
def _softcap_loss_grad(logits, targets, cap):
    """Exact softcap cross entropy and d(loss_sum)/d(logits), in float32."""
    u = torch.tanh(logits.float() / cap)
    z = cap * u
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    loss = (lse.squeeze(-1) - z.gather(1, targets[:, None]).squeeze(1)).sum()
    dz = (z - lse).exp()
    dz = dz.scatter_add(1, targets[:, None], -torch.ones_like(targets[:, None], dtype=dz.dtype))
    dz = dz * (1 - u.square())
    return loss, dz.to(logits.dtype)


class _LinearCE(torch.autograd.Function):
    """Compute linear-CE gradients during forward, avoiding checkpoint recomputation.

    Accumulates weight gradients in FP32; retains dx/dw, never the N*vocabulary
    logits. Backward handles arbitrary scalar upstream gradient (including GA).
    Only first-order differentiation is supported, as required by training.
    """
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, x, w, targets, cap, chunk, use_triton):
        dtype = torch.get_autocast_dtype('cuda') if x.is_cuda and torch.is_autocast_enabled('cuda') else x.dtype
        xc, wc = x.to(dtype), w.to(dtype)
        dx = torch.empty_like(x)
        dw = torch.zeros_like(w)
        loss = x.new_zeros((), dtype=torch.float32)
        for start in range(0, len(x), chunk):
            xs = xc[start:start+chunk]
            logits = F.linear(xs, wc)
            if use_triton:
                from video_model_ce_triton import softcap_loss_grad_inplace
                ls, dz = softcap_loss_grad_inplace(logits, targets[start:start+chunk], cap)
            else:
                ls, dz = _softcap_loss_grad(logits, targets[start:start+chunk], cap)
            loss.add_(ls)
            dx[start:start+chunk].copy_(dz @ wc)
            dw.add_((dz.t() @ xs).to(w.dtype))
        ctx.save_for_backward(dx, dw)
        return loss

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad):
        dx, dw = ctx.saved_tensors
        return dx * grad, dw * grad, None, None, None, None


def linear_ce(x, w, targets, cap, chunk=1024, use_triton=False):
    return _LinearCE.apply(x, w, targets, cap, chunk, use_triton)


@torch.compile
def muon_update(p, grad, buf, lr, momentum, wd, k):
    """Same Muon math as take4, with elementwise passes compiled/fused.

    lr and momentum are device scalars so the warmup does not recompile.
    """
    buf.lerp_(grad.bfloat16(), 1 - momentum)
    u = grad.bfloat16().lerp_(buf, momentum)
    shp = u.shape
    u = u.reshape(-1, shp[-2] // k, shp[-1])
    scale = 0.2 * max(u.size(-2), u.size(-1)) ** 0.5
    tr = u.size(-2) > u.size(-1)
    X = u.mT if tr else u
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        A = X @ X.mT
        X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
    u = (X.mT if tr else X).reshape(shp)
    p.mul_(1 - lr * wd)
    p.add_(u.to(p.dtype) * (-lr * scale))
