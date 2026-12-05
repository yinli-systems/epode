#!/usr/bin/env python3
"""make_rbias2_prod.py (flagship pod; 2026-12-05,).
Writes code_owner/train_owner_generic_rbias2.py from THIS pod's frozen train_owner_generic.py with exactly the two edits validated on the
single-B300 replays (router_bias_fix_20261204/make_rbias.py + exp_1m_format_20261204/make_rbias2.py): env switches KF_ROUTER_BIAS_MODE /
KF_ROUTER_BIAS_PROP_LR (proportional balancing update) and KF_ROUTER_LR_MULT (router AdamW LR = mult x --lr; unset = the original 0.1).
With the switches unset the behaviour is the original. The frozen file is only read. The result must have the sha of the copy used on the
experiment pod (31b2e4f4...), which proves it is the same code."""
import hashlib, os, sys
CO = "/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner"
ORIG = f"{CO}/train_owner_generic.py"; T = f"{CO}/train_owner_generic_rbias2.py"
want_orig = "3c54905e0cb6cbba7a6185e8b4f4d91ccdf90b4f9991dde6a71232ba584f87f8"; want_copy = "31b2e4f4e4ea523e0f3016837e68adf4c5f0c4e591aec9a5bef28071c07403e9"
sh = lambda b: hashlib.sha256(b).hexdigest()
src = open(ORIG, "rb").read(); assert sh(src) == want_orig, sh(src); src = src.decode()
old = "m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()"
lines = [l for l in src.split("\n") if l.strip() == old]; assert len(lines) == 1, len(lines)
ind = lines[0][:len(lines[0]) - len(lines[0].lstrip())]
new = "\n".join([ind + "if RB_MODE == 'prop':   # rbias test copy 2026-12-04: clamped proportional balancing update",
                 ind + "    mu = m.load.mean(); m.bias.add_((RB_PROP_LR or a.router_bias_lr) * ((mu - m.load) / mu.clamp_min(1.)).clamp_(-1., 1.))",
                 ind + "else:",
                 ind + "    m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load))",
                 ind + "m.bias.sub_(m.bias.mean()); m.load.zero_()"])
src = src.replace(lines[0], new)
anchor = "import numpy as np, torch\n"; assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "RB_MODE = os.environ.get('KF_ROUTER_BIAS_MODE', 'sign'); RB_PROP_LR = float(os.environ.get('KF_ROUTER_BIAS_PROP_LR', '0') or 0)   # rbias test copy\n"
                  "assert RB_MODE in ('sign', 'prop'), RB_MODE\nprint(json.dumps(dict(event='router_bias_mode', mode=RB_MODE, prop_lr=RB_PROP_LR)), flush=True)\n")
o2 = "dict(params=router, lr=a.lr * .1, weight_decay=0.)"; assert src.count(o2) == 1
src = src.replace(o2, "dict(params=router, lr=a.lr * float(os.environ.get('KF_ROUTER_LR_MULT', '0.1') or 0.1), weight_decay=0.)")
a2 = "print(json.dumps(dict(event='router_bias_mode', mode=RB_MODE, prop_lr=RB_PROP_LR)), flush=True)\n"; assert src.count(a2) == 1
src = src.replace(a2, a2 + "print(json.dumps(dict(event='router_lr_mult', mult=float(os.environ.get('KF_ROUTER_LR_MULT', '0.1') or 0.1))), flush=True)   # rbias2 test copy\n")
b = src.encode(); assert sh(b) == want_copy, ("copy sha differs from the validated one", sh(b))
compile(src, T, "exec")
if os.path.exists(T):
    assert sh(open(T, "rb").read()) == want_copy, "existing copy differs"; print("EXISTS", T, want_copy)
else:
    open(T + ".new", "wb").write(b); os.replace(T + ".new", T); print("WROTE", T, sh(open(T, "rb").read()))
