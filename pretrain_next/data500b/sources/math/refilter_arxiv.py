"""Second-pass filter of my own norm/math/amt_arxiv (audit round: preamble remnants / documents that start mid-paper). usage: refilter_arxiv.py <tag>
Reads norm/math/amt_arxiv/part-<tag>-*.jsonl.zst, writes norm/math/amt_arxiv_v2 with same tag. Extra rejects: '\\begin{document}' or '\\maketitle' inside first 10k chars (preamble remnant);
text starting with \\subsection/\\subsubsection/\\appendix/\\newtheorem/\\newcommand/\\bibliography/\\end{ / \\section*{Acknowledg (document does not start at the beginning of a paper)."""
import sys, glob, os, re, json
from normlib import ShardWriter, read_shard
tag = sys.argv[1]; SRC = "/opt/pretrain_next/data500b/norm/math/amt_arxiv"; OUT = "/opt/pretrain_next/data500b/norm/math/amt_arxiv_v2"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
BAD_START = re.compile(r"\s*\\(subsection|subsubsection|appendix|newtheorem|newcommand|renewcommand|bibliography|end\{|section\*\{Acknowledg|section\*\{\\refname|def\\)")
SEL = ("AutoMathText arxiv lm_q1q2_score band >= 0.50; 8000..600000 chars; no TeX-macro debris (>=3 preamble macro lines in first 4000 chars); tex_ratio <= 0.30; bib_frac <= 0.3; "
       "second pass: no \\begin{document}/\\maketitle in first 10k chars, must start at a paper beginning (not \\subsection/\\appendix/acknowledgement/...)")
w = ShardWriter(OUT, "amt_arxiv", "math", "arXiv papers (mixed author licences; AutoMathText cc-by-sa-4.0 wrapper)", "math-ai/AutoMathText", "arxiv", "221818ca115f0c1f63eccd4f600ed963866ae5d9", SEL, tag)
n = 0
for f in sorted(glob.glob(f"{SRC}/part-{tag}-*.jsonl.zst")):
    for r in read_shard(f):
        n += 1; t = r["text"]
        if "\\begin{document}" in t[:10000] or "\\maketitle" in t[:10000] or BAD_START.match(t): w.reject(); continue
        w.add(t, r["lang"], orig_id=r["id"].split(":", 1)[1], url=r.get("url"), meta=r["meta"])
print(tag, "in", n, w.close(), flush=True)
