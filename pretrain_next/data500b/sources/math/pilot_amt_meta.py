import json, sys
from pilot_inspect import rows
for p in sys.argv[1:]:
    for r in rows(p, 2):
        print(p.split("/")[-1], {k:(str(v)[:120]) for k,v in r.items() if k!="text"})
        print("  meta keys:", list(r["meta"].keys()) if isinstance(r["meta"],dict) else r["meta"][:300])
