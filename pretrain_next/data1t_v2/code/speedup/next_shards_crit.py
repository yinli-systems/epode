#!/usr/bin/env python3
"""next_shards_crit.py N - like code/next_shards.py (same eligibility: accepted source, no .fdone, not .shipped, not .tlock; paused groups
FD_PAUSE_GROUPS default en_ref) but critical-path ordered (speedup agent 2026-12-01): groups in FD_FIRST_GROUPS (default en_web) come
first (round-robin over their sources in PRIORITY order); other groups only fill the list after them. Ordering only - no output change."""
import glob, json, os, sys
sys.path.insert(0, "/opt/fd1t/code")
from next_shards import PRIORITY, R


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    first = [g for g in os.environ.get("FD_FIRST_GROUPS", "en_web").split(",") if g]
    acc = {s: c for s, c in json.load(open(f"{R}/code/accepted_cuts.json")).items() if not s.startswith("_")}
    order = [s for s in PRIORITY if s in acc] + sorted(s for s in acc if s not in PRIORITY)
    paused = set(filter(None, os.environ.get("FD_PAUSE_GROUPS", "en_ref").split(",")))
    # 2026-12-01 14:05 en_web cut-off ((a), via fix_blockers): nemotron_cc_v1_hq norm is NOT filtered / shipped any more
    # (it is backed up then deleted by fix_blockers); never claim (.tlock) or ship (.shipped) its shards.
    excl = set(filter(None, os.environ.get("FD_EXCLUDE_SOURCES", "nemotron_cc_v1_hq").split(",")))
    tiers = {}
    for s in order:
        g = acc[s]["group"]
        if g in paused or s in excl: continue
        q = []
        for f in sorted(glob.glob(f"{R}/norm/{g}/{s}/part-*.jsonl.zst")):
            b = os.path.basename(f)
            if os.path.exists(f"{R}/clean/{g}/{s}/{b}.fdone") or os.path.exists(f + ".shipped") or os.path.exists(f + ".tlock"):
                continue
            q.append(f[len(R) + 1:])
        if q: tiers.setdefault(first.index(g) if g in first else len(first), []).append(q)
    out = []
    for t in sorted(tiers):
        queues = tiers[t]
        while queues and len(out) < n:
            for q in list(queues):
                out.append(q.pop(0))
                if not q: queues.remove(q)
                if len(out) >= n: break
    print("\n".join(out))


if __name__ == "__main__":
    main()
