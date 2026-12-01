"""check_code_sources_access.py (fix_blockers task 3): can the pod's HF login list / read candidate real-source-code and en_web repos?
Lists the top-level tree and the total size of matching files; downloads nothing. Never prints a token."""
import sys
from huggingface_hub import HfApi
a = HfApi()
C = [("bigcode/starcoderdata", None), ("codeparrot/github-code-clean", None), ("HuggingFaceTB/stack-edu", None), ("common-pile/stackv2_edu_filtered", None),
     ("tokyotech-llm/swallow-code-v2", "stage5-auto-format/"), ("OpenCoder-LLM/opc-annealing-corpus", None), ("nvidia/Nemotron-Pretraining-Code-v1", None),
     ("openbmb/Ultra-FineWeb", "data/ultrafineweb_en/"), ("HuggingFaceFW/fineweb-edu", "data/"), ("mlfoundations/dclm-baseline-1.0", None)]
for repo, pre in C:
    try:
        fs = [x for x in a.list_repo_tree(repo, repo_type="dataset", recursive=True, path_in_repo=pre.rstrip("/") if pre else None) if hasattr(x, "size")]
        tot = sum(x.size or 0 for x in fs); print(f"{repo} {pre or ''} OK files={len(fs)} size_GB={tot / 2**30:.1f} e.g. {[x.path for x in fs[:2]]}", flush=True)
    except Exception as e:
        print(repo, "FAIL", type(e).__name__, str(e)[:160], flush=True)
