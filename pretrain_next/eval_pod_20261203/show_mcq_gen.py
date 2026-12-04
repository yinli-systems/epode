#!/usr/bin/env python3
"""show_mcq_gen.py A.json [B.json] [N] (2026-12-04): prints the mcq_gen_diag.py records of one or two models side by side, question
by question: the question, the 4 options (* = gold), then for each model: letter probs (std5), the top next tokens, and what it wrote
under std5 / txt5 / open0 / chat0. Plus the pointing/copy generations."""
import json, sys
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[2].endswith(".json") else None
N = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 12
names = ["flag" if "step" in A["ckpt"] else "A"] + (["saga"] if B else [])
for n in range(N):
    ra = A["records"][n]; print(f"\n=== [{n}] {ra['subject']}  gold {ra['gold']}\nQ: {ra['q'][:300]}")
    for j, c in enumerate(ra["choices"]): print(f"   {'*' if 'ABCD'[j] == ra['gold'] else ' '}{'ABCD'[j]}. {c[:110]}")
    for nm, R in zip(names, [A] + ([B] if B else [])):
        r = R["records"][n]; lp = " ".join(f"{l}{p:.2f}" for l, p in zip("ABCD", r["std_lp"])); top = ", ".join(f"{t!r}:{p:.2f}" for t, p in r["std_top"][:5])
        print(f" [{nm}] letters {lp} | null {' '.join(f'{p:.2f}' for p in r['null_lp'])} | rot->{r['rot_pick']} allA->{r['allA_pick']} allD->{r['allD_pick']}")
        print(f"        top: {top}")
        print(f"        std5 : {r['gen_std'][:120]!r}")
        print(f"        txt5 : {r['gen_txt'][:160]!r}  parse={r['txt_parse']['letter']},{r['txt_parse']['text_opt']}")
        print(f"        open0: {r['gen_open'][:160]!r}")
        print(f"        chat0: {r['gen_chat'][:220]!r}")
for kind in ("point", "copy"):
    print(f"\n##### {kind}")
    for n in range(min(8, len(A[kind]["gen_examples"]))):
        e = A[kind]["gen_examples"][n]
        print(f"  ...{e['tail'][-110:]!r}\n     gold {e['gold']} | flag: {e['out'][:40]!r}" + (f" | saga: {B[kind]['gen_examples'][n]['out'][:40]!r}" if B else ""))
