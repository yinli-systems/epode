import json, ast, collections, re, random, sys
random.seed(2)
FA = re.compile(r"\*\*Final Answer\*\*\s*\n+\s*(?:\\\[\s*)?\\boxed\{[^\n]*\}\s*(?:\\\]\s*)?\n\n", re.S)
for f in sys.argv[1:]:
    st = collections.Counter(); L = collections.defaultdict(list); ex = {}
    for l in open(f"/opt/pubdata_posttrain/final/{f}.jsonl"):
        r = json.loads(l)
        if str(r["verified"]) != "True": continue
        m = r["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
        a = m[-1]["content"]; k = (r["source"], r["task"].split("_")[0], r["language"], str(r["has_reasoning"]))
        st[k] += 1
        hit = list(FA.finditer(a))
        if hit:
            s = a[hit[-1].end():]; st[k + ("marker",)] += 1; L[k].append(len(s))
            if len(s) < 2500: st[k + ("marker_le2500",)] += 1
            if k not in ex and random.random() < 0.01: ex[k] = s
        elif str(r["has_reasoning"]) == "False" and len(a) < 2500: st[k + ("noreason_le2500",)] += 1
    for k, c in sorted(st.items()): print(f, k, c)
    for k, s in ex.items(): print("=== EX", k, "\n", s[:700], "\n...", s[-300:])
