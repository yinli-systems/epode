# data41 download, second version (2026-11-20): the snapshot version reported DL_OK after HTTP 429 with files missing.
# Per file: compare the local size with the Hub listing, download missing / short files one by one (4 threads), back off
# on 429, and finish with a full check (DL41B_VERIFY ok/missing per folder). Token read from file, never printed.
import os, time, concurrent.futures as cf
os.environ["HF_TOKEN"] = open("/opt/t18/secrets/hf.token").read().strip()
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(); REPO = "allenai/dolmino-mix-1124"; DST = "/workspace/kf_data41/raw/dolmino-mix-1124"
DIRS = ["data/math/tinyGSM-MIND", "data/math/tulu_math", "data/math/metamath-owmfilter", "data/math/mathcoder2-synthmath"]
def listing():
    for a in range(20):
        try:
            return [(x.path, x.size) for d in DIRS for x in api.list_repo_tree(REPO, path_in_repo=d, repo_type="dataset", recursive=True) if getattr(x, "size", None)]
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "LIST_RETRY", repr(e)[:120], flush=True); time.sleep(60 * (a + 1))
    raise SystemExit("LIST_FAIL")
F = listing(); print(time.strftime("%H:%M:%S"), "LISTED", len(F), "files", round(sum(s for _, s in F) / 1e9, 2), "GB", flush=True)
def ok(p, s):
    q = f"{DST}/{p}"; return os.path.exists(q) and os.path.getsize(q) == s
def get(ps):
    p, s = ps
    for a in range(12):
        if ok(p, s): return 1
        try:
            hf_hub_download(REPO, p, repo_type="dataset", local_dir=DST)
        except Exception as e:
            time.sleep(30 * (a + 1) if "429" in repr(e) else 10)
    return int(ok(p, s))
todo = [x for x in F if not ok(*x)]; print(time.strftime("%H:%M:%S"), "TODO", len(todo), flush=True)
done = 0
with cf.ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, todo):
        done += 1
        if done % 200 == 0: print(time.strftime("%H:%M:%S"), "PROGRESS", done, "/", len(todo), flush=True)
for d in DIRS:
    sub = [x for x in F if x[0].startswith(d + "/")]; good = sum(ok(*x) for x in sub)
    print(time.strftime("%H:%M:%S"), "DL41B_VERIFY", d, good, "/", len(sub), "OK" if good == len(sub) else "MISSING", flush=True)
print("DL41B_DONE", flush=True)
