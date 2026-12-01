#!/usr/bin/env python3
"""Headline main-eval BPB from a score_valsuite.py result json: python main_bpb.py manifest.json res.json"""
import json, sys
man = json.load(open(sys.argv[1])); r = json.load(open(sys.argv[2])); m = r.get('metrics', r)
def get(k):
    v = m[k]; return v['value'] if isinstance(v, dict) else v
g = {k: sum(get(f'vs_bpb_{s}') for s in ss) / len(ss) for k, ss in man['groups'].items()}
out = {'main_bpb': sum(g.values()) / len(g), **{f'bpb_{k}': v for k, v in g.items()},
       **{f'bpb_{s}': get(f'vs_bpb_{s}') for s in man['slices']}}
print(json.dumps(out, indent=1))
