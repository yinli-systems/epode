#!/usr/bin/env python3
"""equiv_check.py WORKDIR N - read-only decision-equivalence check of edited shared pipeline code vs its backups (copied into WORKDIR first).
WORKDIR/{old,new}/ each hold filter_docs.py, decontam.py, neardup_join.py (+ lib/). For N docs per mode (en/zh/math/code) from fixed norm shards:
  filter: (reason, md5(text)) identical;  decon: per-doc strict/LM drop decision + hit count identical;  minhash: signature arrays identical.
Prints mismatch counts and up to 3 examples per check."""
import sys, os, io, json, glob, hashlib, importlib.util, itertools
import numpy as np, zstandard as zstd
W, N = sys.argv[1], int(sys.argv[2])
SAMPLES = dict(en="/opt/fd1t/norm/en_web/fineweb_edu_s4", zh="/opt/fd1t/norm/zh/cci4_zh_high", math="/opt/fd1t/norm/math/finemath_4plus", code="/opt/fd1t/norm/code/stackv2_edu")


def load(side, name):
    d = f"{W}/{side}"; sys.path.insert(0, f"{d}/lib")
    spec = importlib.util.spec_from_file_location(f"{name}_{side}", f"{d}/{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.pop(0); return m


def docs(mode):
    fs = sorted(glob.glob(f"{SAMPLES[mode]}/part-*.jsonl.zst"))[:3]; out = []
    for f in fs:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            out.append(json.loads(l))
            if len(out) >= N: return out
    return out


res = {}
F0, F1 = load("old", "filter_docs"), load("new", "filter_docs")
F0.LID.load(); F1.LID.load()
D0, D1 = load("old", "decontam"), load("new", "decontam")
z = np.load("/opt/fd1t/decon/master_index13.npz")
for D in (D0, D1): D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]
if "S.bloom" in open(f"{W}/new/decontam.py").read():           # same construction as the new cmd_scan
    _b = np.zeros(1 << 23, dtype=np.uint64); _g1 = D1.S.grams; _g2 = D1.S.grams * np.uint64(11400714819323198485)
    np.bitwise_or.at(_b, (_g1 >> np.uint64(6)) & np.uint64(0x7fffff), np.uint64(1) << (_g1 & np.uint64(63)))
    np.bitwise_or.at(_b, (_g2 >> np.uint64(35)) & np.uint64(0x7fffff), np.uint64(1) << ((_g2 >> np.uint64(29)) & np.uint64(63)))
    D1.S.bloom = _b
M0, M1 = load("old", "neardup_join"), load("new", "neardup_join")
for mode in SAMPLES:
    ds = docs(mode); mm = dict(filter=[], decon=[], minhash=[]); s0, s1 = set(), set(); c0, c1, k0, k1 = {}, {}, {}, {}
    for r in ds:
        a = F0.filter_one(dict(r), F0.pick_mode(r, "auto", r.get("source", "")), s0); b = F1.filter_one(dict(r), F1.pick_mode(r, "auto", r.get("source", "")), s1)
        ka = (a[0], hashlib.md5(a[2].encode()).hexdigest()); kb = (b[0], hashlib.md5(b[2].encode()).hexdigest())
        if ka != kb: mm["filter"].append((r["id"], a[0], b[0]))
        t = a[2]
        g0, _ = D0.grams(t, c0); g1, _ = D1.grams(t, c1)
        def hits(D, g):
            if not len(g): return 0
            pos = np.searchsorted(D.S.grams, g); pos[pos >= len(D.S.grams)] = 0; return int((D.S.grams[pos] == g).sum())
        if not np.array_equal(g0, g1) or hits(D0, g0) != hits(D1, g1): mm["decon"].append((r["id"], hits(D0, g0), hits(D1, g1)))
        if not np.array_equal(M0.signature(t, k0), M1.signature(t, k1)): mm["minhash"].append(r["id"])
    # full decon scan path (incl. any bloom prefilter / strict-vs-LM logic) on the same normalised texts
    tmp = f"{W}/tmp_{mode}.jsonl.zst"
    with open(tmp, "wb") as fh:
        zw = zstd.ZstdCompressor().stream_writer(fh)
        for r in ds: zw.write((json.dumps(dict(id=r["id"], text=F0.filter_one(dict(r), F0.pick_mode(r, "auto", r.get("source", "")), set())[2]), ensure_ascii=False) + "\n").encode())
        zw.close()
    for D, tag in ((D0, "old"), (D1, "new")):
        o = f"{W}/scan_{mode}_{tag}.npz"
        if os.path.exists(o): os.remove(o)
        D.scan_shard((tmp, o, 1, ""))
    ka, kb = np.load(f"{W}/scan_{mode}_old.npz")["keep"], np.load(f"{W}/scan_{mode}_new.npz")["keep"]
    mm["decon_scan"] = [int(i) for i in np.flatnonzero(ka != kb)]
    res[mode] = {k: dict(n_docs=len(ds), mismatches=len(v), examples=v[:3]) for k, v in mm.items()}
    print(mode, json.dumps(res[mode]), flush=True)
json.dump(res, open(f"{W}/EQUIV_REPORT.json", "w"), indent=1)
