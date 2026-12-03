#!/usr/bin/env python3
"""show_math_examples.py A.json B.json: same arithmetic items and GSM8K problems side by side (read only)."""
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
idx = [0, 7, 120, 133, 210, 215, 305, 311, 402, 419, 455, 499]
for i in idx:
    x, y = a["arith_all"][i], b["arith_all"][i]
    print(f"AR | {x['kind']} | {x['q']} = {x['r']} || 2000 chat: {x['chat']!r} || 3000 chat: {y['chat']!r} || 3000 plain: {y['plain']!r}")
for x, y in zip(a["gsm8k_free_examples"][:6], b["gsm8k_free_examples"][:6]):
    print(f"GS | gold {x['gold']} | {x['q'][:160]!r}\n   2000 ({x['ok']}): {x['reply'][:330]!r}\n   3000 ({y['ok']}): {y['reply'][:330]!r}")
