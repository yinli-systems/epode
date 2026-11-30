#!/usr/bin/env python3
"""add_synth_picks_1130.py - register the 5synthetic picks (2026-11-30, SYNTH_CANDIDATES_20261130_zh.md) in
/opt/fd1t/code/accepted_cuts.json. Backs the file up first; idempotent; atomic replace."""
import json, os, shutil, time
P = "/opt/fd1t/code/accepted_cuts.json"
GATE = "2026-11-30 synth review: saga-native filter v1.2 + rules + long_cot + decon + dedup; SYNTHETIC: <=2 epochs in s1"
NEW = {
    "nemo_math_textbooks": dict(group="math", domain="math_syn", top=None, gate=GATE + "; math_syn <= 50% of math tokens"),
    "nemo_cc_math_4plus_mind": dict(group="math", domain="math_syn", top=None, gate=GATE + "; math_syn <= 50% of math tokens; every 2nd file"),
    "nemo_wiki_rewrite": dict(group="en_ref", domain="wiki", top=None, gate=GATE + "; epochs counted together with wiki_en"),
    "nemo_code_concepts": dict(group="code", domain="code_syn", top=None, gate=GATE + "; completion-style python with doctests"),
    "nemo_spec11_small": dict(group="synth", domain="synth_misc", top=None, gate=GATE + "; formal logic / economics MC + algorithmic"),
}
d = json.load(open(P))
bak = P + ".bak_synth_" + time.strftime("%H%M", time.gmtime())
shutil.copy2(P, bak)
added = [k for k in NEW if k not in d]
for k in added: d[k] = NEW[k]
tmp = P + ".tmp"; json.dump(d, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, P)
print("backup", bak, "added", added, "total", len(d))
