#!/usr/bin/env python3
"""restore_reels_chunk.py --chunk X [--sidecar-root DIR] [--out DIR] : rebuild the ORIGINAL parts of an in-place compacted chunk from the compacted
parts + the removed-doc sidecars (compact_reels_chunk.py --inplace-approved). Writes to --out (default /opt/fd1t/fix_blockers/restored/<chunk>)
and checks every rebuilt part has the original length; never touches reels_s1. (fix_blockers 2026-12-01)"""
import argparse, glob, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True); ap.add_argument("--sidecar-root", default="")
ap.add_argument("--out", default=""); a = ap.parse_args(); src = os.environ.get("FD1T_REELS_ROOT", "/opt/fd1t/reels_s1") + f"/{a.chunk}"; out = a.out or f"/opt/fd1t/fix_blockers/restored/{a.chunk}"
os.makedirs(out, exist_ok=True)
for p in sorted(glob.glob(f"{src}/part-*.u16")):
    pn = os.path.basename(p)[:-4]; sc = (f"{a.sidecar_root}/{a.chunk}" if a.sidecar_root else f"{src}/_removed_v2") + f"/{pn}.removed.npz"; y = np.fromfile(p, np.uint16)
    if not os.path.exists(sc): y.tofile(f"{out}/{pn}.u16"); continue
    z = np.load(sc); st, ln, tk = z["start"], z["length"], z["tokens"]; res = np.empty(int(z["n_old"]), np.uint16)
    o = 0; r = 0; t = 0
    for s0, l0 in zip(st.tolist(), ln.tolist()):        # original = kept tokens with the removed docs re-inserted at their old offsets
        k = s0 - o; res[o:s0] = y[r:r + k]; r += k; res[s0:s0 + l0] = tk[t:t + l0]; t += l0; o = s0 + l0
    res[o:] = y[r:]; assert r + len(res) - o == len(y) and t == len(tk)
    res.tofile(f"{out}/{pn}.u16"); print(pn, "restored", len(res))
