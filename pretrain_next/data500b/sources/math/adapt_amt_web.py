"""math-ai/AutoMathText data/web/<band>.jsonl -> norm/math/amt_web (OpenWebMath pages with LM score). usage: adapt_amt_web.py <band e.g. 0.60-0.65>
Selection: band >= 0.55 (file level), domain in curated allowlist (math_web_allow.py), >= 600 chars. Raw band files are downloaded to raw/math/amt_web/ beforehand and deleted after use."""
import os, sys, json
from normlib import ShardWriter
from math_web_allow import allowed
from web_filters import web_reject
band = sys.argv[1]; OUT = "/opt/pretrain_next/data500b/norm/math/amt_web"
RAW = f"/opt/pretrain_next/data500b/raw/math/amt_web/data/web/{band}.jsonl"
SEL = "AutoMathText web (OpenWebMath-derived) lm_q1q2_score band >= 0.55; domain/host in strict curated allowlist v2 (math_web_allow.py); >= 600 chars; web_filters.web_reject (revision pages, comment threads/UI boilerplate, stripped formulas)"
if ShardWriter.is_done(OUT, band): sys.exit(0)
w = ShardWriter(OUT, "amt_web", "math", "cc-by-sa-4.0 (AutoMathText) / odc-by (OpenWebMath); page content under original site terms", "math-ai/AutoMathText",
                "web", "221818ca115f0c1f63eccd4f600ed963866ae5d9", SEL, band)
n = 0
for l in open(RAW, encoding="utf-8"):
    r = json.loads(l); n += 1; m = r["meta"]; t = r["text"]
    if not allowed(m.get("domain"), r.get("url")) or len(t) < 600: w.reject(); continue
    if web_reject(r.get("url"), t): w.reject(); continue
    meta = dict(domain="math", kind="web", site=m.get("domain"), lm_q1q2_score=m.get("lm_q1q2_score"), lm_q1_score=m.get("lm_q1_score"),
                lm_q2_score=m.get("lm_q2_score"), openwebmath_score=m.get("openwebmath_score"), openwebmath_perplexity=m.get("openwebmath_perplexity"),
                date=r.get("date"), n_chars=len(t))
    w.add(t, "en", orig_id=None, url=r.get("url"), meta=meta)
print(band, "in", n, w.close(), flush=True)
