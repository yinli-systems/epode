import re, collections, pyarrow.parquet as pq, glob
p = glob.glob("/opt/fd1t/raw/chinese_cosmopedia_probe/data/*.parquet")[0]
rows = pq.read_table(p, columns=["text", "score", "data_format"]).slice(0, 60000).to_pylist()
def rep(s):
    s = re.sub(r"\s", "", s); g = [s[i:i + 8] for i in range(max(0, len(s) - 7))]
    return 0.0 if len(g) < 20 else 1 - len(set(g)) / len(g)
xs = sorted(r["score"] for r in rows if r["score"] is not None); n = len(xs)
print("score quantiles", [round(xs[int(q * (n - 1))], 3) for q in (0, .1, .25, .5, .75, .9, 1)])
for f in ("middle school textbook", "college textbook", "wikihow"):
    rs = [r for r in rows if r["data_format"] == f]
    for lo, hi in ((-9, xs[n // 4]), (xs[n // 4], xs[n // 2]), (xs[n // 2], xs[3 * n // 4]), (xs[3 * n // 4], 99)):
        b = [r for r in rs if lo <= (r["score"] or 0) < hi][:800]
        if b: print(f"  {f:24s} score [{lo:.2f},{hi:.2f}) n={len(b)} rep>0.2={sum(rep(r['text'])>.2 for r in b)/len(b):.3f} median_chars={sorted(len(r['text']) for r in b)[len(b)//2]}")
lead = collections.Counter(r["text"].strip().split("\n")[0][:20] for r in rows if "textbook" in r["data_format"]).most_common(12)
print("first lines", lead)
