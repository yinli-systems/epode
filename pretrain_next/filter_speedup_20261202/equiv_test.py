"""Byte-identical check: filter_docs.run_shard original vs fastpre-patched on real shards (first N docs each). Temp dirs only.
usage: equiv_test.py MODE(orig|fast) OUTROOT shard..."""
import os, sys, io, time, json, hashlib, zstandard as zstd
sys.path.insert(0, "/opt/fd1t/code/pipeline"); sys.path.insert(0, "/opt/pretrain_next/filter_speedup_20261202"); os.chdir("/opt/fd1t")
import filter_docs as F
mode, root, shards = sys.argv[1], sys.argv[2], sys.argv[3:]
if mode == "fast":
    import fastpre; fastpre.patch(vars(F))
F.LID.load(); N = int(os.environ.get("NDOCS", 20000)); tot = 0
for src in shards:
    b = os.path.basename(src); ind = f"{root}/in"; os.makedirs(ind, exist_ok=True); dst = f"{ind}/{b}"
    if not os.path.exists(dst):
        with zstd.ZstdCompressor().stream_writer(open(dst + ".part", "wb")) as w:
            for i, l in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(src, "rb")), encoding="utf-8")):
                if i >= N: break
                w.write(l.encode())
        os.replace(dst + ".part", dst)
    o = f"{root}/{mode}/out"; a = f"{root}/{mode}/audit"; os.makedirs(o, exist_ok=True); os.makedirs(a, exist_ok=True)
    t = time.time(); F.run_shard((dst, o, a, "auto", b)); dt = time.time() - t; tot += dt
    h = hashlib.md5(); [h.update(c) for c in iter(lambda r=zstd.ZstdDecompressor().stream_reader(open(f"{o}/{b}", "rb")): r.read(1 << 20), b"")]
    st = json.load(open(f"{o}/{b}.stats.json")); st = {k: v for k, v in st.items() if "sec" not in k and "time" not in k}
    print(json.dumps(dict(shard=b[:70], sec=round(dt, 1), out_md5=h.hexdigest(), stats_md5=hashlib.md5(json.dumps(st, sort_keys=True).encode()).hexdigest())), flush=True)
print("TOTAL_SEC", round(tot, 1))
