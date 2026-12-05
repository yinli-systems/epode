"""My own independent solutions for 6 sampled Epode-bench code tasks, written from the MODEL-VISIBLE prompt only,
run against the bench's hidden tests. Usage: python3 bench_code_mysolutions.py PRIVATE_CODE.jsonl
"""
import json
import sys
import time
from functools import lru_cache


def ca05_r1_p2(d):  # code_a_0042: multiplicity min(u,w), collapse positive to one -> sorted intersection set
    return sorted(set(d['a']) & set(d['b']))


def ca17_r5_p1(d):  # code_a_0169: cooldown 5 (indices differ by >5), at most k picks incl. zero, maximize
    a, k = d['a'], d['k']
    n = len(a)
    NEG = float('-inf')
    # best[i][j]: best total using positions < i with j picks (last pick anywhere before i)
    best = [[NEG] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        best[i][0] = 0
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            skip = best[i - 1][j]
            p = i - 1  # picking index p; previous pick must be <= p-6, i.e. among the first p-5 positions
            prev = best[p - 5][j - 1] if p - 5 >= 0 else (0 if j - 1 == 0 else NEG)
            take = a[i - 1] + prev if prev != NEG else NEG
            best[i][j] = max(skip, take)
    return max(best[n])


def cb46_v1(d):  # code_b_0451: Hamiltonian path from 0, all edges admitted, fuel 1+color, recharge resets, precedence
    n = d['n']
    adj = [[] for _ in range(n)]
    for u, v, w, c in d['edges']:
        adj[u].append((v, w, 1 + c))
    rech = set(d.get('recharge') or [])
    pre = [0] * n
    for a, b in d.get('precedence') or []:
        pre[b] |= 1 << a
    B = d['budget']
    INF = float('inf')
    full = (1 << n) - 1
    if pre[0]:
        return -1

    @lru_cache(maxsize=None)
    def go(mask, last, fuel):
        if mask == full:
            return 0
        best = INF
        for v, w, c in adj[last]:
            if mask >> v & 1:
                continue
            if pre[v] & ~mask:
                continue
            nf = fuel + c
            if nf > B:
                continue
            if v in rech:
                nf = 0
            r = go(mask | 1 << v, v, nf)
            if r + w < best:
                best = r + w
        return best
    r = go(1, 0, 0)
    go.cache_clear()
    return -1 if r == INF else r


def cb08_v4(d):  # code_b_0074: 8-neighbourhood, torus wrap, sorted patch sizes
    g = d['grid']
    H, W = len(g), len(g[0])
    seen = [[False] * W for _ in range(H)]
    out = []
    for i in range(H):
        for j in range(W):
            if g[i][j] and not seen[i][j]:
                st = [(i, j)]
                seen[i][j] = True
                c = 0
                while st:
                    x, y = st.pop()
                    c += 1
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == dy == 0:
                                continue
                            a, b = (x + dx) % H, (y + dy) % W
                            if g[a][b] and not seen[a][b]:
                                seen[a][b] = True
                                st.append((a, b))
                out.append(c)
    return sorted(out)


def ca35_r4_p2(d):  # code_a_0348: no two adjacent, weight = base + (|reward| mod 3), total weight exactly budget, maximize
    items, B = d['items'], d['budget']
    NEG = None
    # dp over position with state (took_prev) -> dict weight->best
    prev_no = {0: 0}
    prev_yes = {}
    for r, bw in items:
        w = bw + abs(r) % 3
        cur_no = dict(prev_no)
        for k2, v in prev_yes.items():
            if k2 not in cur_no or v > cur_no[k2]:
                cur_no[k2] = v
        cur_yes = {}
        for k2, v in prev_no.items():
            nw = k2 + w
            if nw <= B and (nw not in cur_yes or v + r > cur_yes[nw]):
                cur_yes[nw] = v + r
        prev_no, prev_yes = cur_no, cur_yes
    cands = [x for x in (prev_no.get(B), prev_yes.get(B)) if x is not None]
    return max(cands) if cands else NEG


def ca43_r1_p2(d):  # code_a_0422: count k-subsets (index order), alternating sum == target mod 2, odd # of negatives
    a, k, t = d['a'], d['k'], d['target']
    M = 2
    # dp[j][s][p]: j chosen, alternating sum mod M, parity of negatives
    dp = [[[0, 0] for _ in range(M)] for _ in range(k + 1)]
    dp[0][0][0] = 1
    for x in a:
        for j in range(min(k, len(a)) - 1, -1, -1):
            sign = 1 if j % 2 == 0 else -1
            for s in range(M):
                for p in range(2):
                    c = dp[j][s][p]
                    if c:
                        dp[j + 1][(s + sign * x) % M][p ^ (x < 0)] += c
    if k > len(a):
        return 0
    return dp[k][t % M][1]


TASKS = {'code_a_0042': ca05_r1_p2, 'code_a_0169': ca17_r5_p1, 'code_b_0451': cb46_v1, 'code_b_0074': cb08_v4,
         'code_a_0348': ca35_r4_p2, 'code_a_0422': ca43_r1_p2}
priv = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r['id'] in TASKS:
        priv[r['id']] = r
for tid, fn in TASKS.items():
    r = priv[tid]
    cases = [('example', e) for e in r['examples']] + [(t['kind'], t) for t in r['tests']]
    fails = []
    t0 = time.time()
    for kind, t in cases:
        try:
            got = fn(json.loads(json.dumps(t['input'])))
        except Exception as e:
            got = 'EXC ' + repr(e)[:80]
        if got != t['expected']:
            fails.append((kind, str(t['input'])[:160], got, t['expected']))
    print(f"{tid} L{r['level']} {r['family']}: {len(cases) - len(fails)}/{len(cases)} pass, {time.time() - t0:.1f}s")
    for f in fails[:3]:
        print('   FAIL', f)
