"""val_clean: writes <reel>/val_clean/ with exact-duplicate val docs removed (resume re-appended some); val/ is left as is."""
import os, sys, json, hashlib
import numpy as np
REEL = sys.argv[1]
os.makedirs(f"{REEL}/val_clean", exist_ok=True)
rep = {}
for f in sorted(os.listdir(f"{REEL}/val")):
    arr = np.fromfile(f"{REEL}/val/{f}", dtype=np.uint32)
    st = np.nonzero(arr == 100257)[0]; en = np.append(st[1:], arr.size)
    seen, keep = set(), []
    for o, e in zip(st, en):
        h = hashlib.blake2b(arr[o:e].tobytes(), digest_size=8).digest()
        if h not in seen:
            seen.add(h); keep.append(arr[o:e])
    out = np.concatenate(keep)
    out.tofile(f"{REEL}/val_clean/{f}.tmp"); os.rename(f"{REEL}/val_clean/{f}.tmp", f"{REEL}/val_clean/{f}")
    rep[f[:-4]] = dict(docs_in=len(st), docs_out=len(keep), tokens_out=int(out.size))
json.dump(rep, open(f"{REEL}/val_clean/val_clean.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if v["docs_in"] != v["docs_out"]}), "total tokens", sum(v["tokens_out"] for v in rep.values()))
