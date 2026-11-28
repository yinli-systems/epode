#!/usr/bin/env python3
"""Print the v13 mix restricted to domains with data under reels13; the trainer normalizes the remaining weights.

usage: mix13.py <reels13> <mix>
pretrain_next: MIX13_STRICT=1 (launch_next.sh sets it) turns a dropped domain into an error (exit 3) instead of a silent
renormalization, so a run can never lose e.g. its chat slice because a directory is missing.
"""
import glob
import os
import sys

root, mix = sys.argv[1:3]
keep, drop = [], []
for item in mix.split(','):
    name = item.split('=')[0]
    ok = any(os.path.getsize(f) > 8193 * 2 for f in glob.glob(f'{root}/{name}/*.u16'))
    (keep if ok else drop).append(item)
print(','.join(keep))
print('dropped', drop, file=sys.stderr)
if drop and os.environ.get('MIX13_STRICT') == '1':
    sys.exit(3)
