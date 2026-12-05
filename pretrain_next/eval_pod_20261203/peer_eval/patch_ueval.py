"""Add UEval (Epode understanding eval v1: 68 scored cells + 68 blind controls, log-likelihood multiple choice, ~2 min per model) as the
first group of /opt/peer_eval/run_model.py (2026-12-05). usage: python3 patch_ueval.py /opt/peer_eval/run_model.py"""
import os, sys
p = sys.argv[1]; s = open(p).read()
assert '"ueval0"' not in s, "already patched"
old = 'GROUPS = [("avg8", AVG8, 0),'
assert s.count(old) == 1
s = s.replace(old, 'GROUPS = [("ueval0", ["ueval", "ueval_blind"], 0), ("avg8", AVG8, 0),')
old2 = '"/opt/flag_eval/epodebench_full/lm_tasks"])'
assert s.count(old2) == 1
s = s.replace(old2, '"/opt/flag_eval/epodebench_full/lm_tasks", "/opt/flag_eval/ueval_v1/lm_tasks"])')
open(p + ".tmp", "w").write(s); os.replace(p + ".tmp", p); print("patched", p)
