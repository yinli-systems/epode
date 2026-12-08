#!/usr/bin/env python3
"""decon_vs_he_mbpp.py PROBLEMS_DIR HE_PARQUET MBPP_PARQUET_GLOB OUT_JSON (2026-12-05): contamination / duplicate check of
EpodeCode against HumanEval (164) and MBPP (974). Three checks per problem:
  1 13-gram overlap: lower-cased word tokens (\w+) of our prompt docstring + canonical solution vs HumanEval prompt+solution and
    MBPP text+code; any shared 13-gram is reported.
  2 entry-point name collision with a HumanEval entry_point or an MBPP top-level function name.
  3 concept similarity: cosine of TF-IDF vectors over the problem statement words (our docstring vs HumanEval docstring / MBPP
    text); the top matches are listed for manual review (concept duplicates are judged by reading, not by a threshold)."""
import glob, importlib.util, json, math, re, sys
from collections import Counter
import pyarrow.parquet as pq
pdir, he_path, mbpp_glob, out = sys.argv[1:5]
probs = []
for f in sorted(glob.glob(pdir + "/*.py")):
    spec = importlib.util.spec_from_file_location("m", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    probs += m.P
W = lambda s: re.findall(r"\w+", s.lower())
def doc(prompt):
    m = re.search(r'"""(.*?)(>>>|""")', prompt, re.S)
    return m.group(1) if m else prompt
he = pq.read_table(he_path).to_pylist()
mb = [r for f in sorted(glob.glob(mbpp_glob)) for r in pq.read_table(f).to_pylist()]
refs = [dict(src="HumanEval/" + r["task_id"].split("/")[-1], text=doc(r["prompt"]), full=r["prompt"] + r["canonical_solution"], name=r["entry_point"]) for r in he]
for r in mb:
    names = re.findall(r"^def (\w+)\(", r["code"], re.M)
    refs.append(dict(src=f"MBPP/{r['task_id']}", text=r["text"], full=r["text"] + "\n" + r["code"], name=names[0] if names else ""))
def grams(ws, n=13):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}
ref_grams = {}
for i, r in enumerate(refs):
    for g in grams(W(r["full"])):
        ref_grams.setdefault(g, set()).add(i)
df = Counter(); docs = [W(r["text"]) for r in refs] + [W(doc(p["prompt"])) for p in probs]
for d in docs:
    df.update(set(d))
N = len(docs)
def vec(ws):
    tf = Counter(ws); v = {w: (c / len(ws)) * math.log(N / (1 + df[w])) for w, c in tf.items()} if ws else {}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / n for w, x in v.items()}
rv = [vec(W(r["text"])) for r in refs]
names = {r["name"]: r["src"] for r in refs if r["name"]}
rep = dict(n_problems=len(probs), n_refs=len(refs), gram_hits=[], name_hits=[], top_similar=[])
sims = []
for p in probs:
    ws = W(doc(p["prompt"]) + " " + p["solution"])
    hits = set()
    for g in grams(ws):
        hits |= ref_grams.get(g, set())
    if hits:
        rep["gram_hits"].append(dict(id=p["id"], refs=sorted(refs[i]["src"] for i in hits)))
    if p["entry"] in names:
        rep["name_hits"].append(dict(id=p["id"], entry=p["entry"], ref=names[p["entry"]]))
    v = vec(W(doc(p["prompt"])))
    best = max(((sum(x * rv[i].get(w, 0.0) for w, x in v.items()), i) for i in range(len(refs))), default=(0, 0))
    sims.append((round(best[0], 3), p["id"], p["entry"], refs[best[1]]["src"], refs[best[1]]["name"], refs[best[1]]["text"][:160].replace("\n", " ")))
sims.sort(reverse=True)
rep["top_similar"] = [dict(sim=s, id=i, entry=e, ref=r, ref_name=n, ref_text=t) for s, i, e, r, n, t in sims[:60]]
json.dump(rep, open(out, "w"), indent=1, ensure_ascii=False)
print("DECON", json.dumps(dict(problems=len(probs), refs=len(refs), gram_hits=len(rep["gram_hits"]), name_hits=len(rep["name_hits"]))))
for h in rep["gram_hits"]:
    print("GRAM", h)
for h in rep["name_hits"]:
    print("NAME", h)
for s in rep["top_similar"][:40]:
    print("SIM", s["sim"], s["id"], s["entry"], "|", s["ref"], s["ref_name"], "|", s["ref_text"][:110])
