"""audit_tok_cmp.py: compare audit_tok.py outputs (transformers 5.22 = vLLM 0.34 venv, 5.25 = vLLM nightly venv, 4.57 = reference) and the
raw tokenizer.json ids, per model and per text. DIFF[i] lists the texts whose ids differ."""
import json
L = {v: {r["model"]: r for r in map(json.loads, open(f"/opt/tmp/tok_{v}.jsonl"))} for v in ["tf522", "tf525", "tf457"]}
def cmp(x, y):
    if not x or not y or "ids" not in x or "ids" not in y: return "n/a"
    d = [str(i) for i, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q]
    return "same" if not d else "DIFF[" + ",".join(d) + "]"
for m in sorted(L["tf522"]):
    a, b, c = L["tf522"][m], L["tf525"].get(m, {}), L["tf457"].get(m, {})
    raw = {"ids": a["raw"]} if a.get("raw") else None
    print(f"{m[:40]:40s} 5.22:{a.get('cls', 'ERR')[:20]:20s} 522v457={cmp(a, c):12s} 522vRAW={cmp(a, raw):12s} 525vRAW={cmp(b, raw):12s} 457vRAW={cmp(c, raw):12s} 457:{(c.get('cls') or c.get('err', ''))[:28]}")
