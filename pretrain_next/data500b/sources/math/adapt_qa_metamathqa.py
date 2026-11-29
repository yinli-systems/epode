"""meta-math/MetaMathQA (395k; all derived from GSM8K / MATH *train* only; `type` column = provenance) -> norm/math/qa_metamathqa"""
import json, re
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
OUT = "/opt/pretrain_next/data500b/norm/math/qa_metamathqa"
p = hf_hub_download("meta-math/MetaMathQA", "MetaMathQA-395K.json", repo_type="dataset", local_dir="/opt/pretrain_next/data500b/raw/math/metamath")
d = json.load(open(p))
SEL = "MATH_SV and MATH_FOBAR dropped (audit); all other rows (provenance GSM_*/MATH_* = train-split augmentations); require response >= 40 chars and a final 'The answer is: X'; synthetic (GPT-3.5)"
w = ShardWriter(OUT, "metamathqa", "math", "mit", "meta-math/MetaMathQA", "default", "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18", SEL, "all")
for k, x in enumerate(d):
    q, r = x["query"].strip(), x["response"].strip()
    m = re.search(r"The answer is:\s*(.+)$", r, re.S)
    if len(r) < 40 or not m or x["type"] in ("MATH_SV", "MATH_FOBAR"): w.reject(); continue   # audit: MATH_SV/MATH_FOBAR ~2 of 4 sampled incoherent (contradiction / 'need more information')
    meta = dict(origin=x["type"], domain="math", problem=q, solution=r, answer=m.group(1).strip(), original_question=x["original_question"], synthetic=True, solution_chars=len(r), kind="qa")
    w.add(f"Problem:\n{q}\n\nSolution:\n{r}", "en", orig_id=k, meta=meta)
print(w.close(), flush=True)
