"""deepopt: Newton-Schulz for NorMuon17 (opt-in DEEPOPT_NS=1) = kf17_opt.newton_schulz17 with the Frobenius normalisation done
on the contiguous storage before the transpose. The original transposes first (tall matrices: expert w2, shared w2, dense w13)
and then divides a transposed view, which runs as a strided, non-vectorised elementwise kernel (profile: ~20 ms/step).
Same expression per element (X / (||X||_F + 1e-7), BF16 in / out); the norm is layout independent (TensorIterator reduces the
same elements; any difference is FP32 summation order). The five iterations are unchanged (same baddbmm calls, same layouts).
"""
import torch


def newton_schulz_dp(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = X.size(-2) > X.size(-1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if tr:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        X = torch.baddbmm(X, torch.baddbmm(A, A, A, beta=b, alpha=c), X, beta=a, alpha=1.0)
    return X.mT if tr else X
