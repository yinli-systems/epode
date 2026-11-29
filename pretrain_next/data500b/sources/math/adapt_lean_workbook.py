"""internlm/Lean-Workbook -> norm/math/lean_workbook. Only rows that ship at least one proof (12.8k of 140k); the SHORTEST proof is rendered, all proofs kept in meta.
Statements without proof (`by sorry`) are not taken."""
import json
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
OUT = "/opt/pretrain_next/data500b/norm/math/lean_workbook"
p = hf_hub_download("internlm/Lean-Workbook", "lean_workbook.json", repo_type="dataset", local_dir="/opt/pretrain_next/data500b/raw/math/lwb")
d = json.load(open(p))
w = ShardWriter(OUT, "lean_workbook", "math", "apache-2.0", "internlm/Lean-Workbook", "default", "2e066e310b2c6d2c27616927ae131f82901c8f1c", "rows with >=1 shipped proof and NL statement >= 60 chars; shortest proof rendered", "all")
for k, x in enumerate(d):
    pr = [s for s in (x["proof"] or []) if s and "sorry" not in s]
    if not pr or len(x["natural_language_statement"].strip()) < 60: w.reject(); continue   # audit: many NL statements are fragments
    best = min(pr, key=len); stmt = x["formal_statement"].rstrip()
    assert stmt.endswith("by sorry"); stmt = stmt[: -len("sorry")].rstrip()
    body = "\n".join("  " + l for l in best.split("\n"))
    nl = x["natural_language_statement"].strip()
    text = f"/-- {nl} -/\nimport Mathlib\n\n{stmt}\n{body}\n"
    meta = dict(origin="lean_workbook:" + x["split"], domain="math", kind="formal", natural_language=nl, formal_statement=x["formal_statement"], proofs=pr[:8], n_proofs=len(pr), tags=x["tags"], answer=x["answer"])
    w.add(text, "code:lean4", orig_id=k, meta=meta)
print(w.close(), flush=True)
