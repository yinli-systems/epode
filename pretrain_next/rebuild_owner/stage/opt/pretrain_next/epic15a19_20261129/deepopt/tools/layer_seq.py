import json, sys, collections
"""Print the GPU kernel sequence of one layer: kernels between the Nth and N+1th occurrence of an anchor kernel (by GPU ts),
with the CPU op stack at launch (same thread)."""
tr = json.load(open(sys.argv[1]))["traceEvents"]; anchor = sys.argv[2]; nth = int(sys.argv[3]); span = int(sys.argv[4]) if len(sys.argv) > 4 else 1
ops = collections.defaultdict(list); launches = {}
for e in tr:
    if e.get("ph") != "X": continue
    if e.get("cat") in ("cpu_op", "user_annotation"): ops[e.get("tid")].append(e)
    if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}): launches[e["args"]["correlation"]] = e
for t in ops: ops[t].sort(key=lambda o: o["ts"])
gpu = sorted([e for e in tr if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"], key=lambda e: e["ts"])
idx = [i for i, e in enumerate(gpu) if anchor in e["name"]]
a, b = idx[nth], idx[nth + span]
import bisect
def stack(l):
    lst = ops.get(l.get("tid"), []); out = []
    for o in lst:
        if o["ts"] > l["ts"]: break
        if o["ts"] + o["dur"] >= l["ts"]: out.append(o["name"])
    return out
tot = 0
for e in gpu[a:b]:
    l = launches.get(e.get("args", {}).get("correlation"))
    st = stack(l) if l else []
    st = [s for s in st if not s.startswith("dp_")]
    shp = ""
    g = e.get("args", {}).get("grid")
    tot += e["dur"]
    print(f'{e["dur"]:8.1f}us  {e["name"][:60]:60s} grid={g}  | {" > ".join(x[:40] for x in st[-3:])}')
print("total us", round(tot, 1))
