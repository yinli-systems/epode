"""Summarize an nsys report: kernel time by category + GPU busy fraction. usage: prof_analyze.py REP.nsys-rep"""
import subprocess, sys, csv, io, re, collections, sqlite3, os
NSYS = '/opt/b300-deepopt-20261120-0830/tools/nsight-systems-2026.1.3-isolated/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nsys'
rep = sys.argv[1]; db = rep.replace('.nsys-rep', '.sqlite')
if not os.path.exists(db): subprocess.run([NSYS, 'export', '--type', 'sqlite', '--force-overwrite', 'true', '-o', db, rep], check=True, capture_output=True)
con = sqlite3.connect(db)
names = dict(con.execute('select id, value from StringIds'))
rows = con.execute('select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
t0 = min(r[0] for r in rows); t1 = max(r[1] for r in rows); span = (t1 - t0) / 1e9
iv = sorted((s, e) for s, e, _ in rows); busy = 0; cs, ce = iv[0]
for s, e in iv[1:]:
    if s > ce: busy += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs
CAT = [('attention (flash)', r'flash|fmha|attn|_attn|mha'), ('MoE grouped GEMM', r'grouped|gmm|_grouped_mm|moe'), ('dense GEMM (cuBLAS nvjet/cutlass)', r'nvjet|cutlass|gemm|sm\d+_xmma|ampere|hopper|blackwell'),
       ('cross-entropy / loss', r'cross|_ce_|ce_|logsumexp|softmax'), ('norm', r'norm|rms'), ('optimizer (NorMuon / newton-schulz / adam)', r'newton|muon|adam|foreach|multi_tensor|_fused_adam'),
       ('triton fused elementwise', r'triton_'), ('copy / cat / index / scatter', r'copy|cat|index|scatter|gather|elementwise_kernel|vectorized|reduce|fill')]
agg = collections.defaultdict(float); cnt = collections.Counter(); top = collections.defaultdict(float)
for s, e, n in rows:
    nm = names.get(n, str(n)); d = (e - s) / 1e9; top[nm[:90]] += d
    for c, pat in CAT:
        if re.search(pat, nm, re.I): agg[c] += d; cnt[c] += 1; break
    else: agg['other'] += d; cnt['other'] += 1
tot = sum(agg.values())
print(f'capture span {span:.1f}s | GPU busy {busy/1e9:.1f}s ({100*busy/1e9/span:.1f}%) | kernel time summed {tot:.1f}s | kernels {len(rows)}')
for c, v in sorted(agg.items(), key=lambda x: -x[1]): print(f'{c:45s} {v:7.2f}s {100*v/tot:5.1f}%  n={cnt[c]}')
print('--- top 15 kernels')
for nm, v in sorted(top.items(), key=lambda x: -x[1])[:15]: print(f'{100*v/tot:5.1f}%  {v:6.2f}s  {nm}')
mc = con.execute("select sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY").fetchone()[0] or 0
print(f'memcpy total {mc/1e9:.2f}s')
