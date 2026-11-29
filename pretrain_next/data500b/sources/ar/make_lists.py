from huggingface_hub import HfApi
api=HfApi(); L="/opt/pretrain_next/data500b/logs/ar/"
def ls(r,p): return sorted(f.path for f in api.list_repo_tree(r,repo_type="dataset",path_in_repo=p,recursive=True) if hasattr(f,"size"))
fw=[p for p in ls("HuggingFaceFW/fineweb-2","data/arb_Arab/train") if p.endswith(".parquet")]
aw=[p for p in ls("lightonai/ArabicWeb24","ArabicWeb24") if p.endswith(".arrow")]
open(L+"list_fw2.txt","w").write("\n".join(fw)+"\n"); open(L+"list_aw24.txt","w").write("\n".join(aw)+"\n"); print(len(fw),len(aw))
