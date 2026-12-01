import json, sys, numpy as np, os, collections
for ix in ["/opt/fd1t/decon/master_index13.npz", "/opt/fd1t/decon/master_index13_v2_118sets.npz"]:
    if os.path.exists(ix):
        z = np.load(ix, mmap_mode="r"); names = list(z["names"]); print(ix, os.path.realpath(ix), len(z["grams"]), len(names)); print(" ".join(map(str, names)))
for f in ["sft_short_math", "sft_short_code", "sft_short_reasoning"]:
    p = f"/opt/pubdata_posttrain/final/{f}.jsonl"
    with open(p) as fh:
        for i, l in enumerate(fh):
            r = json.loads(l)
            if i == 0:
                print("==", f, list(r.keys()))
                print({k: (str(v)[:300]) for k, v in r.items()})
            if i >= 2: break
