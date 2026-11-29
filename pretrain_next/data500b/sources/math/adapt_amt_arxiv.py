"""math-ai/AutoMathText data/arxiv/<band>/<file>.jsonl -> norm/math/amt_arxiv (RedPajama arXiv LaTeX sources with LM math score). usage: adapt_amt_arxiv.py <relpath>
Selection: score band >= 0.50 (file level); >= 8000 chars; <= 600k chars; TeX-macro debris (>=3 preamble-macro lines in first 4000 chars) rejected;
formula soup (tex_ratio > 0.30) rejected; bibliography-dominated (bib_frac > 0.3) rejected. Raw file downloaded, processed, deleted."""
import os, sys, json
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
from tex_metrics import tex_ratio, debris_lines, bib_frac
rel = sys.argv[1]; tag = rel.replace("data/arxiv/", "").replace(".jsonl", "").replace("/", "_")
OUT = "/opt/pretrain_next/data500b/norm/math/amt_arxiv"; RAW = "/opt/pretrain_next/data500b/raw/math/amt_arxiv"
SEL = "AutoMathText arxiv lm_q1q2_score band >= 0.50; 8000..600000 chars; no TeX-macro debris (>=3 preamble macro lines in first 4000 chars); tex_ratio <= 0.30; bib_frac <= 0.3"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
for a in range(4):
    try: p = hf_hub_download("math-ai/AutoMathText", rel, repo_type="dataset", local_dir=RAW); break
    except Exception as e: print("retry", a, e, flush=True)
w = ShardWriter(OUT, "amt_arxiv", "math", "arXiv papers (mixed author licences; AutoMathText cc-by-sa-4.0 wrapper)", "math-ai/AutoMathText", "arxiv",
                "221818ca115f0c1f63eccd4f600ed963866ae5d9", SEL, tag)
n = 0; why = {}
for l in open(p, encoding="utf-8"):
    r = json.loads(l); n += 1; t = r["text"]; m = r["meta"]; L = len(t)
    tr = tex_ratio(t)
    reason = ("short" if L < 8000 else "long" if L > 600000 else "debris" if debris_lines(t) >= 3 else "texsoup" if tr > 0.30 else
              "bib" if bib_frac(t) > 0.3 else None)
    if reason: why[reason] = why.get(reason, 0) + 1; w.reject(); continue
    meta = dict(domain="math", kind="arxiv", arxiv_id=m.get("arxiv_id"), title=m.get("title") or r.get("title"), subjects=m.get("subjects"), yymm=m.get("yymm"),
                lm_q1q2_score=m.get("lm_q1q2_score"), lm_q1_score=m.get("lm_q1_score"), lm_q2_score=m.get("lm_q2_score"), tex_ratio=round(tr, 4), n_chars=L)
    w.add(t, "en", orig_id=m.get("arxiv_id"), url=r.get("url"), meta=meta)
print(tag, "in", n, "rejected", why, w.close(), flush=True); os.remove(p)
