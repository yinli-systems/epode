"""rules_eval.py GOLD.jsonl: for each rules_v2 reason, how many gold docs it hits and their grade mix (precision on C/D)."""
import sys, json, collections, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rules_v2 import rule_reason
G = {"wiki_zh": "zh", "cci4_zh_high": "zh", "megamath_web_pro": "math", "stackv2_edu": "code"}
c = collections.defaultdict(collections.Counter); tot = collections.Counter()
for l in open(sys.argv[1]):
    r = json.loads(l); why = rule_reason(r["text"], G.get(r["src"], "en_web"), r["src"]); tot[r["grade"]] += 1
    if why: c[why][r["grade"]] += 1
print("gold grades", dict(tot))
for k, v in c.items(): print(f"{k:22s} hits={sum(v.values()):3d} C/D={v['C'] + v['D']:3d} A/B={v['A'] + v['B']:3d}  {dict(v)}")
