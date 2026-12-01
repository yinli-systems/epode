#!/usr/bin/env python3
"""verify_compaction_keys.py --chunk X - exact post-compaction check (fix_blockers 2026-12-01; replaces the slow full v2 re-scan on the
critical path before launch; the re-scan still runs later as a read-only audit). READ-ONLY.
For every part: the per-document keys (two 64-bit polynomial hashes + length, heldout_clean_v1.part_keys) of the COMPACTED part must equal the
ORIGINAL part's keys (fix_blockers/dockeys/<chunk>.npz, computed before compaction) with exactly the removed documents
(_removed_v2/part-NNNN.removed.npz starts) taken out, in the same order. That proves: every listed doc is gone, nothing else changed.
Exit 0 and prints KEYCHECK_OK, else exit 1."""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, "/opt/fd1t/code/fix_blockers")
from heldout_clean_v1 import part_keys
ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True); a = ap.parse_args()
R = f"/opt/fd1t/reels_s1/{a.chunk}"; z = np.load(f"/opt/fd1t/fix_blockers/dockeys/{a.chunk}.npz")
K, P, S = z["keys"], z["part"], z["start"]; bad = 0; tot_rm = 0
for i, p in enumerate(sorted(glob.glob(f"{R}/part-*.u16"))):
    pn = os.path.basename(p)[:-4]; sel = P == i; ko, so = K[sel], S[sel]
    rf = f"{R}/_removed_v2/{pn}.removed.npz"; rm = np.load(rf)["start"] if os.path.exists(rf) else np.zeros(0, np.int64)
    keep = ~np.isin(so, rm); assert keep.sum() == len(so) - len(rm), (pn, "removed start not a doc start in the original")
    kn, _ = part_keys(p)
    ok = len(kn) == keep.sum() and np.array_equal(kn, ko[keep])
    tot_rm += len(rm); bad += not ok
    print(pn, "docs", len(so), "removed", len(rm), "OK" if ok else "MISMATCH", flush=True)
print("KEYCHECK_OK" if not bad else f"KEYCHECK_FAIL parts={bad}", a.chunk, "removed", tot_rm)
sys.exit(1 if bad else 0)
