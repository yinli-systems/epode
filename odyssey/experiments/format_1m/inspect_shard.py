#!/usr/bin/env python3
"""inspect_shard.py SHARD OUT_JSON (pod vm9; 2026-12-04, router-bias fix prep): structure of one flagship pair shard (keys, owner
counts, om/oa group sizes, dtypes) and its reels state + step, saved as JSON (the reels state is needed to extract the exact training rows)."""
import json, sys, collections, torch
s = torch.load(sys.argv[1], map_location='cpu', weights_only=False, mmap=True)
own = s['owner']; W = s['world']
info = dict(keys=sorted(s.keys()), step=s['step'], rank=s['rank'], world=W, n_model=len(s['model']),
            owner_counts=collections.Counter(str(v) for v in own.values()),
            model_dtypes=collections.Counter(str(v.dtype) for v in s['model'].values()),
            om_groups=[{k: (len(v) if k == 'params' else v) for k, v in g.items()} for g in s['om']['param_groups']],
            om_state_n=len(s['om']['state']), om_state_keys=sorted(next(iter(s['om']['state'].values())).keys()),
            om_buf_dtype=str(next(iter(s['om']['state'].values()))['buf'].dtype),
            guard_state=s.get('guard_state'), cfg=s.get('cfg'), rope=s.get('rope'))
if 'oa' in s:
    info['oa_groups'] = [{k: (len(v) if k == 'params' else v) for k, v in g.items()} for g in s['oa']['param_groups']]
    info['reels'] = s['reels']
names = list(own); first = [n for n in names if own[n] < W][:5]; shared = [n for n in names if own[n] >= W][:12]
info['first_owned'] = first; info['shared_sample'] = shared
info['n_named'] = len(names)
json.dump(info, open(sys.argv[2], 'w'), default=str, indent=1)
print(json.dumps({k: v for k, v in info.items() if k not in ('reels', 'cfg')}, default=str)[:3000])
