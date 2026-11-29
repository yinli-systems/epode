"""per-domain doc/char counts of an AutoMathText web band file -> work json. usage: file out"""
import sys, json, collections
dom = collections.defaultdict(lambda: [0, 0]); n = 0
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); m = r["meta"]; d = m.get("domain") or "?"
    x = dom[d]; x[0] += 1; x[1] += len(r["text"]); n += 1
json.dump(dom, open(sys.argv[2], "w")); print(sys.argv[1], n, len(dom))
