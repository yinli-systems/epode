# CPU unit test of extreme_v2._logn_scale (imports only the helper source, no GPU)
import os, math, types, torch, re
src = open("/opt/pretrain_next/extreme_tp_20261129/code/extreme_v2.py").read()
h = src[src.index("import math as _math"):src.index("def install_extreme_v2(")]
for base in ("0", "4096"):
    g = dict(os=types.SimpleNamespace(environ={"EXTREME_LOGN_BASE": base}), torch=torch); exec(h, g)
    M = types.SimpleNamespace
    cu = torch.tensor([0, 5000, 6000, 20000], dtype=torch.int32)        # docs of 5000, 1000, 14000 tokens
    glob, loc = M(cu=cu, max_seq=14000, window=0), M(cu=cu, max_seq=14000, window=1024)
    sg = g["_logn_scale"](glob, 20000); sl = g["_logn_scale"](loc, 20000)
    print("base", base, "local:", sl, "global None:", sg is None)
    if sg is not None:
        exp = lambda p: max(1.0, math.log(p + 1) / math.log(4096))
        for i, p in [(0, 0), (4095, 4095), (4999, 4999), (5000, 0), (5999, 999), (6000, 0), (19999, 13999)]:
            assert abs(sg[i].item() - exp(p)) < 1e-6, (i, sg[i].item(), exp(p))
        print("ok: pos4095->", sg[4095].item(), "pos4999->", round(sg[4999].item(), 4), "doc3 last (pos 13999)->", round(sg[19999].item(), 4),
              "| ones below 4096:", bool((sg[:4095] == 1).all()), "| doc2 all ones:", bool((sg[5000:6000] == 1).all()))
