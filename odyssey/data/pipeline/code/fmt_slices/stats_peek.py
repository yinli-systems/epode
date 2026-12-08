"""stats_peek.py DIR [N] - merge worker stats of a build dir and print the top counters"""
import collections, glob, json, sys
d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
agg = {k: collections.Counter() for k in ("stats", "families", "templates", "tasks", "tokens")}; secs = []; fin = 0
for f in glob.glob(f"{d}/stats/w*.json"):
    x = json.load(open(f)); secs.append(x["secs"]); fin += x["final"]
    for k in agg: agg[k].update(x[k])
print("workers", len(secs), "final", fin, "max secs", round(max(secs or [0])))
print("tokens", {k: f"{v / 1e6:.2f}M" for k, v in sorted(agg["tokens"].items())})
for k, v in agg["stats"].most_common(n): print(v, k)
