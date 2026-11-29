import json, sys, bisect, collections
tr = json.load(open(sys.argv[1]))["traceEvents"]; want = sys.argv[2]
ann = sorted([e for e in tr if e.get("cat") == "user_annotation" and e.get("ph") == "X" and e.get("name") == want], key=lambda e: e["ts"])
launch = {}
for e in tr:
    if e.get("cat") in ("cuda_runtime", "cuda_driver") and e.get("ph") == "X" and "correlation" in e.get("args", {}):
        launch[e["args"]["correlation"]] = e["ts"]
gpu = [e for e in tr if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"]
c = collections.defaultdict(lambda: [0, 0.0])
for e in gpu:
    lt = launch.get(e.get("args", {}).get("correlation"))
    if lt is None: continue
    if any(a["ts"] <= lt <= a["ts"] + a["dur"] for a in ann):
        k = e["name"][:110]; c[k][0] += 1; c[k][1] += e["dur"]
tot = sum(v[1] for v in c.values())
print(want, "windows", len(ann), "gpu ms total", round(tot / 1e3, 2))
for k, v in sorted(c.items(), key=lambda kv: -kv[1][1])[:int(sys.argv[3]) if len(sys.argv) > 3 else 25]:
    print(f"{v[0]:6d} {v[1]/1e3:9.2f} ms  {k}")
