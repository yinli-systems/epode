"""verify_decon_fast.py SHARD N: grams()/signature() of the fast versions == original versions on N docs, and timing."""
import sys, os, io, json, time, itertools
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/pipeline"); sys.path.insert(0, f"{H}/pipeline/lib")
import numpy as np, zstandard as zstd
import decontam as A, decontam_v10_orig as A0, neardup_join as B, neardup_join_orig as B0
docs = [json.loads(l)["text"] for l in itertools.islice(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(sys.argv[1], "rb")), encoding="utf-8"), int(sys.argv[2]))]
for name, f0, f1 in (("grams", lambda t, c: A0.grams(t, c)[0], lambda t, c: A.grams(t, c)[0]), ("sig", B0.signature, B.signature)):
    c0, c1 = {}, {}; t = time.time(); r0 = [f0(d, c0) for d in docs]; t0 = time.time() - t; t = time.time(); r1 = [f1(d, c1) for d in docs]; t1 = time.time() - t
    same = all(np.array_equal(a, b) for a, b in zip(r0, r1)); print(name, "IDENTICAL" if same else "DIFFERENT", f"orig {t0:.1f}s fast {t1:.1f}s")
