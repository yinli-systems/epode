#!/usr/bin/env python3
"""Add global-layer logn attention scaling to extreme_v2.FastFusedPostProjAttn (2026-12-02; PRETRAIN_LESSONS D3 / H1).
q_global *= max(1, ln(pos_in_doc + 1) / ln(EXTREME_LOGN_BASE)); backward multiplies dq by the same factor.
OFF unless EXTREME_LOGN_BASE > 0 (env). Global layers are recognised by their VarlenMask.window == 0; the in-document
position comes from mask.cu (doc boundaries, as attention is document-masked). Refuses to patch twice; backs up the file."""
import sys, shutil, hashlib
p = sys.argv[1]; s = open(p).read()
assert "_logn_scale" not in s, "already patched"
A1 = "                oq, ok, rq, rk = QK._forward_op(q, k, qn_w, kn_w, cos, sin, float(qk_eps), False, False)\n"
A2 = "                ctx.has_v1 = has_v1\n"
A3 = "                    doq, dok, dov = torch.autograd.grad(fa, (oq_d, ok_d, ov_d), dfa, retain_graph=False)\n"
for a in (A1, A2, A3): assert s.count(a) == 1, a
s = s.replace(A1, A1 +
"                lg = _logn_scale(mask, N)\n"
"                if lg is not None:\n"
"                    oq = (oq.reshape(N, n_head, head_dim).float() * lg[:, None, None]).to(oq.dtype).view_as(oq)\n")
s = s.replace(A2, A2 + "                ctx.logn = lg\n")
s = s.replace(A3, A3 +
"                if ctx.logn is not None:   # d/d(oq) of (oq * s) = s * d/d(oq*s)\n"
"                    doq = (doq.float() * ctx.logn[:, None, None]).to(doq.dtype)\n")
helper = '''
# ---- global-layer logn attention scaling (2026-12-02) ------------------------------------------------------------
# Saga 7B long-context study (saga_longctx/RESULTS_zh.md sec.4.3): with QK-norm the attention logit range does not grow with
# length, so at 16K the global layers' attention is diluted; q * max(1, ln(pos+1)/ln 4096) on the global layers lifted
# RULER@16k without hurting <=4K. Off unless EXTREME_LOGN_BASE > 0. Position = position inside the document.
import math as _math
_LOGN_BASE = float(os.environ.get('EXTREME_LOGN_BASE', '0') or 0)
_LOGN_CACHE = [None, None]


def _logn_scale(mask, N):
    if _LOGN_BASE <= 0 or getattr(mask, 'window', 1) != 0:
        return None
    if _LOGN_CACHE[0] is mask:
        return _LOGN_CACHE[1]
    cu = mask.cu.long()
    idx = torch.arange(N, device=cu.device)
    seg = torch.searchsorted(cu, idx, right=True) - 1
    pos = (idx - cu[seg]).float()
    sc = (torch.log(pos + 1.0) / _math.log(_LOGN_BASE)).clamp_min_(1.0)
    _LOGN_CACHE[0], _LOGN_CACHE[1] = mask, sc
    return sc

'''
anchor = "def install_extreme_v2("
assert s.count(anchor) == 1
s = s.replace(anchor, helper + "\n" + anchor)
shutil.copy(p, p + ".bak_pre_logn_20261202")
open(p, "w").write(s)
print("patched", hashlib.md5(s.encode()).hexdigest())
