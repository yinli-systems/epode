import json
for l in open("/opt/data22/pad22.log"):
    if l.startswith("MCQPAD22_DONE"):
        r = json.loads(l[14:]); k = r["ten_option_keys"]; tot = sum(k.values()) or 1
        print(f'{r["src"].split("/")[-1]:18s} seed {r["seed"]:5d} docs {r.get("docs")} tokens {r.get("tokens")} questions {r.get("questions")} padded {r.get("padded")} as is {r.get("left_as_is")} | options {r["options"]} | ten-option key share min/max {round(100 * min(k.values(), default=0) / tot, 2)}/{round(100 * max(k.values(), default=0) / tot, 2)}')
    else: print(l.strip()[:200])
