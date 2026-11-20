# Download the data41 sources to /workspace/kf_data41/raw. Token read from file, never printed.
import os, sys, time
os.environ["HF_TOKEN"] = open("/opt/t18/secrets/hf.token").read().strip()
from huggingface_hub import snapshot_download
J = [("allenai/dolmino-mix-1124", ["data/math/tinyGSM-MIND/*", "data/math/tulu_math/*", "data/math/metamath-owmfilter/*", "data/math/mathcoder2-synthmath/*"]),
     ("HuggingFaceTB/cosmopedia", ["data/stanford/*", "data/khanacademy/*", "data/openstax/*"])]
for repo, pats in J:
    for p in pats:
        for a in range(5):
            try:
                t = time.time(); snapshot_download(repo, repo_type="dataset", allow_patterns=[p], local_dir="/workspace/kf_data41/raw/" + repo.split("/")[1], max_workers=8)
                print(time.strftime("%H:%M:%S"), "DL_OK", repo, p, round(time.time() - t), "s", flush=True); break
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "DL_RETRY", repo, p, a, repr(e)[:200], flush=True); time.sleep(60)
        else:
            print("DL_FAIL", repo, p, flush=True)
print("DL41_DONE", flush=True)
