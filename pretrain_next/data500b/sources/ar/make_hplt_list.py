from huggingface_hub import HfApi
api=HfApi(); out=[]
for k in range(1,6):
    fs=sorted(f.path for f in api.list_repo_tree("HPLT/HPLT2.0_cleaned",repo_type="dataset",path_in_repo=f"ara_Arab_{k}",recursive=True) if hasattr(f,"size") and f.path.endswith(".parquet"))
    out+=fs[::3]            # every 3rd file of each of the 5 sets: files are domain/crawl-ordered, so striding spreads domains and crawls (egress-conscious)
open("/opt/pretrain_next/data500b/logs/ar/list_hplt.txt","w").write("\n".join(out)+"\n"); print(len(out))
