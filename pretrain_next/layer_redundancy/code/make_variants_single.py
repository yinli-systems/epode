#!/usr/bin/env python3
"""Variant lists for the single-layer ablations (phase 2, no training): x24q itself, and for every layer l:
drop the whole block, zero attention, zero the FFN / MoE (routed + shared), zero only the shared expert, zero only the routed
experts. Written in chunks of --chunk variants (one <= 20 min GPU job each)."""
import json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variants'); os.makedirs(D, exist_ok=True)
L, MOE = 24, list(range(2, 24))
chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 11
V = [dict(name='x24q', spec={})]
for l in range(L):
    V.append(dict(name=f'drop_L{l:02d}', spec=dict(drop=[l])))
for l in range(L):
    V.append(dict(name=f'zattn_L{l:02d}', spec=dict(zero_attn=[l])))
for l in range(L):
    V.append(dict(name=f'zffn_L{l:02d}', spec=dict(zero_ffn=[l])))
for l in MOE:
    V.append(dict(name=f'zshared_L{l:02d}', spec=dict(zero_shared=[l])))
for l in MOE:
    V.append(dict(name=f'zrouted_L{l:02d}', spec=dict(zero_routed=[l])))
V.append(dict(name='x24q_again', spec={}))                      # run-to-run noise of the in-place edit / undo loop
for i in range(0, len(V), chunk):
    json.dump(V[i:i + chunk], open(f'{D}/single_{i // chunk:02d}.json', 'w'), indent=0)
print(len(V), 'variants in', (len(V) + chunk - 1) // chunk, 'chunks')
