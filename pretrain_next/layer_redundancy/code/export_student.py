#!/usr/bin/env python3
"""Export a compressed x24q (a phase-2 variant) as the --student of train_text13_heal.py / an eval checkpoint for build_any.
Drops are renumberings of the raw x24q tensors (exact fp16 values); merged blocks come from lr_merge on the HF model (bf16).
Output: {"model": sd (training-model names, blocks renumbered), "types": [{orig, is_global, is_moe}], "spec", "cfg"}.
usage: export_student.py --spec '{"drop": [12, 13]}' --out ../ckpt/student_x.pt"""
import argparse, json, os, re, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as C
ap = argparse.ArgumentParser(); ap.add_argument('--spec', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); spec = json.loads(a.spec)
raw = torch.load(C.X24Q, map_location='cpu', weights_only=False)
sd, cfg = raw['model'], json.load(open(C.CFG))
L = cfg['n_layer']; G = cfg['global_every']
gl = lambda l: (l % G == G - 1) or l == L - 1
drop = set(spec.get('drop', []))
merged = {}
if spec.get('merge'):
    import lr_merge as LM
    m = C.build_x24q()
    for e in spec['merge']:
        nb = LM.merged_block(m, e['layers'], e.get('how', 'avg'), e.get('w'), e.get('match', 'route'), e.get('align_hidden', False))
        merged[e['layers'][0]] = {k: v.detach().cpu() for k, v in nb.state_dict().items()}
        drop |= set(e['layers'][1:])
    del m
assert not spec.get('zero_ffn'), 'export supports drop / merge / zero_attn only'
zattn = set(spec.get('zero_attn', []))         # attention removed: wo zeroed (train with --train-only excluding these wo)
keep = [l for l in range(L) if l not in drop]
out = {k: v for k, v in sd.items() if not k.startswith('blocks.')}
for new, l in enumerate(keep):
    src = merged.get(l) or {k[len(f'blocks.{l}.'):]: v for k, v in sd.items() if k.startswith(f'blocks.{l}.')}
    for k, v in src.items():
        if not k.endswith('.load'):
            out[f'blocks.{new}.{k}'] = torch.zeros_like(v) if (l in zattn and k == 'attn.wo.weight') else v
types = [dict(orig=l, is_global=gl(l), is_moe=l >= cfg['n_dense']) for l in keep]
cfg2 = dict(cfg, n_layer=len(keep), n_dense=sum(not t['is_moe'] for t in types))
torch.save(dict(model=out, types=types, spec=spec, cfg=cfg2), a.out)
print('EXPORTED', a.out, len(keep), 'blocks', json.dumps(types))
