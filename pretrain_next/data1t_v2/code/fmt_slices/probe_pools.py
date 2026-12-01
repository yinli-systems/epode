import json, ast, collections, random, sys
random.seed(1)
f = sys.argv[1]
st = collections.Counter(); ex = []
for l in open(f"/opt/pubdata_posttrain/final/{f}.jsonl"):
    r = json.loads(l)
    v = str(r["verified"]) == "True"; hr = str(r["has_reasoning"]) == "True"; n = int(r["n_tok_reply"])
    key = (r["source"], r["language"], v, hr)
    st[key + ("all",)] += 1
    if n <= 700: st[key + ("le700",)] += 1
    if n <= 400: st[key + ("le400",)] += 1
    if v and random.random() < 0.0004 and len(ex) < 4: ex.append(r)
for k, c in sorted(st.items()): print(k, c)
for r in ex:
    m = r["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    print("=====", r["id"], r["task"], r["n_tok_reply"], r["meta"])
    print("USER:", m[0]["content"][:600]); a = m[-1]["content"]; print("ASSIST HEAD:", a[:500]); print("...ASSIST TAIL:", a[-900:])
