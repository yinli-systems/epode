import os,sys
from huggingface_hub import HfApi
api=HfApi()
for rid,pfx in [("openbmb/Ultra-FineWeb","data/ultrafineweb_zh"),("openbmb/Ultra-FineWeb","data/ultrafineweb_en"),("nvidia/Nemotron-CC-v2","High-Quality"),("nvidia/Nemotron-CC-v2","Diverse-QA"),("mlfoundations/dclm-baseline-1.0-parquet",""),("BAAI/CCI4.0-M2-Base-v1",""),("LLM360/MegaMath","megamath-web-pro"),("HuggingFaceTB/stack-edu",""),("OpenCoder-LLM/opc-annealing-corpus",""),("nvidia/Nemotron-CC-Math-v1","4plus"),("HuggingFaceFW/fineweb-2","data/cmn_Hani"),("nvidia/OpenMathReasoning",""),("opencsg/Fineweb-Edu-Chinese-V2.1","")]:
  try:
    fs=api.list_repo_tree(rid,repo_type="dataset",path_in_repo=pfx or None,recursive=True)
    t=sum(getattr(f,'size',0) or 0 for f in fs)
    print(rid,pfx,round(t/1e9,1),"GB",flush=True)
  except Exception as e: print(rid,pfx,"ERR",type(e).__name__,str(e)[:80],flush=True)
