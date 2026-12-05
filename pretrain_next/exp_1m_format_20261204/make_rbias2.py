#!/usr/bin/env python3
"""make_rbias2.py. TEST COPY only (the frozen
trainer and rbias copy are untouched): code_owner/train_owner_generic_rbias2.py = train_owner_generic_rbias.py + env KF_ROUTER_LR_MULT
(default 0.1 = the original rule router LR = 0.1 x --lr). Root cause found 12-05: the flagship's router rows are still at their init norm
(1.25-1.38 at step 8000 in every MoE layer) while Saga's grew to 16-22 in the early layers; the flagship's router LR is 0.1 x 4e-4 = 4e-5
(Saga's was 0.1 x 3e-3 = 3e-4, 7.5x higher), so the routers barely learn and the bias decides. The per-step schedule (g['lr'] = base x f)
uses the constructed base, so the multiplier holds after a resume too. Prints the copy's sha256."""
import hashlib
CO = "/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner"
src = open(f"{CO}/train_owner_generic_rbias.py").read()
old = "dict(params=router, lr=a.lr * .1, weight_decay=0.)"
assert src.count(old) == 1, src.count(old)
new = "dict(params=router, lr=a.lr * float(os.environ.get('KF_ROUTER_LR_MULT', '0.1') or 0.1), weight_decay=0.)"
src = src.replace(old, new)
anchor = "print(json.dumps(dict(event='router_bias_mode', mode=RB_MODE, prop_lr=RB_PROP_LR)), flush=True)\n"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "print(json.dumps(dict(event='router_lr_mult', mult=float(os.environ.get('KF_ROUTER_LR_MULT', '0.1') or 0.1))), flush=True)   # rbias2 test copy\n")
T = f"{CO}/train_owner_generic_rbias2.py"; open(T, "w").write(src)
print("RBIAS2", T, hashlib.sha256(open(T, "rb").read()).hexdigest())
