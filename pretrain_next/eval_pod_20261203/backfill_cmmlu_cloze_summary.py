#!/usr/bin/env python3
"""backfill_cmmlu_cloze_summary.py STEP=VAL[,STEP=VAL] (eval pod; 2026-12-04, CMMLU cloze 5-shot made a standard column).
Adds the column cmmlu_cloze5 to /opt/flag_eval/results/SUMMARY.tsv: header gets the name, every row is padded to the old width and gets an
11th field, filled for the LAST row of each given step (values measured on the B300 with the same tasks), empty elsewhere.
Backup first: SUMMARY.tsv.bak_20261204 (kept if it already exists)."""
import os, shutil, sys
P = '/opt/flag_eval/results/SUMMARY.tsv'; B = P + '.bak_20261204'
if not os.path.exists(B): shutil.copy2(P, B)
vals = dict(x.split('=') for x in sys.argv[1].split(','))
L = open(P).read().rstrip('\n').split('\n'); hdr = L[0].split('\t')
assert hdr[-1] != 'cmmlu_cloze5', 'already has the column'
W = len(hdr); last = {}
for i, l in enumerate(L[1:], 1): last[l.split('\t')[0]] = i
out = ['\t'.join(hdr + ['cmmlu_cloze5'])]
for i, l in enumerate(L[1:], 1):
    f = l.split('\t'); f += [''] * (W - len(f)); s = f[0]
    out.append('\t'.join(f[:W] + [vals[s] if s in vals and last[s] == i else '']))
open(P + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(P + '.tmp', P)
print('\n'.join(out[:1] + out[-4:]))
