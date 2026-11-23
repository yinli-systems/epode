"""Numerical and derivative parity for assistant-only fused CE.

Run on a CUDA GPU in the Keyframe virtualenv; no model checkpoint needed.
"""
import torch
import torch.nn.functional as F

import sft_masked_ce


def reference(x, w, t, cap):
    y = F.linear(x, w).float()
    y = cap * torch.tanh(y / cap)
    return F.cross_entropy(y, t, reduction="sum", ignore_index=-100)


def check(dtype, triton_mode, target_ratio):
    torch.manual_seed(317)
    n, d, v = 31, 64, 317
    device = "cuda"
    xx = torch.randn(n, d, device=device, dtype=dtype)
    ww = torch.randn(v, d, device=device, dtype=dtype) * 0.04
    target = torch.randint(0, v, (n,), device=device)
    target[torch.rand(n, device=device) > target_ratio] = -100
    target[0] = 1

    xa = xx.detach().clone().requires_grad_(True)
    wa = ww.detach().clone().requires_grad_(True)
    xb = xx.detach().clone().requires_grad_(True)
    wb = ww.detach().clone().requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        lref = reference(xa, wa, target, 30.0)
        lopt = sft_masked_ce.linear_ce_assistant_only(xb, wb, target, 30.0, 16, triton_mode)
    lref.backward()
    lopt.backward()
    delta_loss = abs(lref.item() - lopt.item())
    delta_dx = (xa.grad.float() - xb.grad.float()).abs().max().item()
    delta_dw = (wa.grad.float() - wb.grad.float()).abs().max().item()
    ignored = xb.grad[target == -100].abs().max().item() if (target == -100).any() else 0.0
    print({"dtype": str(dtype), "triton": triton_mode,
           "valid": int((target != -100).sum()), "loss_abs": delta_loss,
           "dx_max_abs": delta_dx, "dw_max_abs": delta_dw, "ignored_dx_max": ignored}, flush=True)
    assert delta_loss < 0.025, (lref.item(), lopt.item())
    assert delta_dx < 0.03, delta_dx
    assert delta_dw < 0.03, delta_dw
    assert ignored == 0.0


if __name__ == "__main__":
    assert torch.cuda.is_available()
    for mode in (False, True):
        for fraction in (0.03, 0.2, 0.7, 0.99):
            check(torch.bfloat16, mode, fraction)
    print("PASS: all masked CE loss / gradients checks")
