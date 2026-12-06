"""make_mix_16000_math.py: batch-1 mix (MIX_batch1_qform.txt) + the math batch,
folded into the step-16000 switch (no extra restart at 17000):
   + math_en_c000 0.014% (54.5M tok; ~2 epochs over the rest of s1, the other ~2 kept for s2)  taken proportionally from nemohq_c*
   + zh_math_c000 0.005% (20.2M tok; ~2 epochs)                                                  taken proportionally from zh_c*
Every other weight unchanged. Checks sum == 1."""
import sys
W = {k: float(v) for k, v in (x.split("=") for x in open(sys.argv[1]).read().strip().split(","))}
add = {"math_en_c000": 0.00014, "zh_math_c000": 0.00005}; N = dict(W)
def take(prefix, amount):
    ks = [k for k in N if k.startswith(prefix)]; tot = sum(N[k] for k in ks)
    for k in ks: N[k] -= amount * N[k] / tot
take("nemohq_c", add["math_en_c000"]); take("zh_c", add["zh_math_c000"]); N.update(add)
s = sum(N.values()); N = {k: v / s for k, v in N.items()}
assert all(v > 0 for v in N.values()) and abs(sum(N.values()) - 1) < 1e-9 and len(N) == len(W) + 2
grp = lambda d, p: sum(v for k, v in d.items() if k.startswith(p))
for p in ["nemohq_c", "zh_c", "math_en", "zh_math", "zh_ency", "en_books", "qform", "code_prob"]:
    print(f"{p:14s} {100*grp(W,p):8.4f}% -> {100*grp(N,p):8.4f}%", file=sys.stderr)
print(",".join(f"{k}={v:.6f}" for k, v in N.items()))
