import json, collections
d=json.load(open("/opt/pretrain_next/data500b/raw/math/pilot/internlm__Lean-Workbook/lean_workbook.json"))
print(collections.Counter(type(x["proof"]).__name__ for x in d), collections.Counter((x["split"], bool(x["proof"]) and x["proof"]!="[]") for x in d))
ok=[x for x in d if x["proof"] and x["proof"]!="[]"]; print(len(ok))
for x in ok[:3]: print(repr(x["proof"])[:500]); print(x["formal_statement"][:200]); print(x["natural_language_statement"][:200]); print()
