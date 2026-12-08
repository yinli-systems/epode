"""Item-by-item comparison of two eval_cfg.py runs: per task, metric mean A / B, items where they differ, B-better vs
A-better counts, exact sign-test p-value (two-sided), and identical generations (for generate tasks)."""
import json, math, os, sys

a_dir, b_dir = sys.argv[1], sys.argv[2]
out = {}


def p_sign(k, n):
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


for f in sorted(os.listdir(a_dir)):
    if not f.startswith('samples_'):
        continue
    task = f[len('samples_'):-len('.jsonl')]
    A = {d['doc_id']: d for d in map(json.loads, open(os.path.join(a_dir, f)))}
    B = {d['doc_id']: d for d in map(json.loads, open(os.path.join(b_dir, f)))}
    ids = sorted(set(A) & set(B))
    metric = next(m for m in ('acc_norm', 'acc', 'exact_match') if A[ids[0]].get(m) is not None)
    va = [float(A[i][metric]) for i in ids]
    vb = [float(B[i][metric]) for i in ids]
    b_better = sum(y > x for x, y in zip(va, vb))
    a_better = sum(x > y for x, y in zip(va, vb))
    same_resp = sum(json.dumps(A[i]['filtered_resps']) == json.dumps(B[i]['filtered_resps']) for i in ids)
    out[task] = dict(metric=metric, n=len(ids), A=sum(va) / len(ids), B=sum(vb) / len(ids), b_better=b_better,
                     a_better=a_better, p_sign=p_sign(b_better, a_better + b_better), same_resps=same_resp / len(ids))
for t, d in out.items():
    print(f"{t:16s} {d['metric']:12s} n={d['n']:5d} A={d['A']:.4f} B={d['B']:.4f} diff={d['B'] - d['A']:+.4f} "
          f"B>A {d['b_better']:3d} A>B {d['a_better']:3d} p={d['p_sign']:.3f} same_resps={d['same_resps']:.3f}")
json.dump(out, open(os.path.join(b_dir, 'compare_vs_A.json'), 'w'), indent=1)
