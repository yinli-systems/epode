"""CPU-only check of the trainer's reel loader: drop masking, val_clean windows, no-delete guard. Starts no training."""
import os, sys, json, glob, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/workspace/keyframe")
import numpy as np
import keyframe_train as kt
R = "/workspace/keyframe/video_model_data_v3/reel_stable_v3"
cut = json.load(open(f"{R}/piqa_cut.json"))
by = collections.defaultdict(list)
for f, d in cut["drop_list"]:
    by[f].append(d)
L = kt.Loader(R, 4, 4096, 0, 1)
print("reel", L.reel, "drop files", L.drop_files, "drop docs", sum(map(len, L.drops.values())), "ids", L._ids()[:3], len(L._ids()))
ok = True
for f in sorted(by)[:6]:
    i = int(f[5:10])
    L._open(i)
    raw = np.memmap(f"{R}/shards/{f}", dtype=np.uint32, mode="r")
    z = np.load(f"{R}/shards/{f[:-4]}.idx.npz")
    lens = z["length"].astype(np.int64); offs = z["offset"].astype(np.int64)
    keep = np.ones(len(lens), bool); keep[by[f]] = False
    exp = np.concatenate([raw[o:o + l] for o, l, k in zip(offs, lens, keep) if k])
    good = np.array_equal(L.data, exp) and (L.data == kt.EOT).sum() == keep.sum()
    ok &= good
    print(f, "dropped", len(by[f]), "tokens removed", raw.size - L.data.size, "match", good)
L2 = kt.Loader(R, 4, 4096, 0, 1, state=dict(root=R, shard=99, pos=0))
try:
    L2._advance(); print("ERROR: no exhaustion"); ok = False
except RuntimeError as e:
    print("exhaustion ok:", str(e)[:80])
n = len(glob.glob(f"{R}/shards/*.bin"))
kt.cleanup_shards(R, "0", 1, 99)
print("shards before/after cleanup", n, len(glob.glob(f"{R}/shards/*.bin")), "pos files", glob.glob(f"{R}/.pos_*"))
ok &= n == len(glob.glob(f"{R}/shards/*.bin")) == 100
V = kt.load_val(f"{R}/val_clean", 4 * 4096, 2)
print("val sources", len(V), {k: (len(v) - 1) // (4 * 4096) for k, v in V.items()})
ok &= len(V) == 19 and all(v[0] == kt.EOT for v in V.values())
print("ALL_OK" if ok else "FAILED")
