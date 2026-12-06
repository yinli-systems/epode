"""make_mix_16000.py: restart batch 1 mix = the live mix with
   + zh_ency_c000 0.065%   (170M tok, ~3 epochs over the rest of s1)  taken proportionally from the zh_c* chunks
   + en_books_c000 0.042%  (110M tok, ~3 epochs)                       taken proportionally from nemohq_c*
   + qform_c000 0.031%     (61M tok, ~4 epochs; only if proxy QF2 passes: QFORM=1) taken proportionally from nemohq_c*
   + code_prob_c000 0.005% (9.7M tok, ~4 epochs)                       taken from code_c000 (Nemotron-CC-Code, tutorial-heavy; lesson C4)
   bench_train_c000 -> removed (replaced by qform; its 0.0022% goes back to nemohq_c*)
Every other weight unchanged. Prints the new mix string and a diff table; checks sum == 1 within 1e-6."""
import os, sys
live = open(sys.argv[1]).read().strip(); W = {k: float(v) for k, v in (x.split("=") for x in live.split(","))}
S = sum(W.values()); assert abs(S - 1) < 1e-4, S
QF = os.environ.get("QFORM", "0") == "1"
add = {"zh_ency_c000": 0.00065, "en_books_c000": 0.00042, "code_prob_c000": 0.00005}
if QF: add["qform_c000"] = 0.00031
N = dict(W); freed = N.pop("bench_train_c000", 0.0)
def take(prefix, amount):
    ks = [k for k in N if k.startswith(prefix)]; tot = sum(N[k] for k in ks)
    for k in ks: N[k] -= amount * N[k] / tot
take("zh_c", add["zh_ency_c000"]); take("nemohq_c", add["en_books_c000"] + add.get("qform_c000", 0) - freed)
N["code_c000"] -= add["code_prob_c000"]
N.update(add); s = sum(N.values()); N = {k: v / s for k, v in N.items()}
assert all(v > 0 for v in N.values()) and abs(sum(N.values()) - 1) < 1e-9
out = ",".join(f"{k}={v:.6f}" for k, v in N.items())
grp = lambda d, p: sum(v for k, v in d.items() if k.startswith(p))
for p in ["zh_c", "nemohq_c", "code_c000", "bench_train", "zh_ency", "en_books", "qform", "code_prob"]:
    print(f"{p:14s} {100*grp(W,p):8.4f}% -> {100*grp(N,p):8.4f}%", file=sys.stderr)
print(out)
