#!/usr/bin/env python3
"""Task-vector merge: base + sum_i w_i (specialist_i - base). All models must share one parent. Reads and writes checkpoints only."""
import argparse, json, os
import torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--parts', required=True, help='path=weight,...'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    base = torch.load(a.base, map_location='cpu', mmap=True, weights_only=False)
    out = {k: v.float().clone() if v.dtype.is_floating_point else v for k, v in base['model'].items()}
    parts = [x.rsplit('=', 1) for x in a.parts.split(',')]
    for path, w in parts:
        sd = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        if sd['cfg'] != base['cfg'] or sd.get('rope') != base.get('rope'):
            raise ValueError('Different architecture or RoPE: ' + path)
        for k, v in sd['model'].items():
            if v.dtype.is_floating_point:
                out[k] += float(w) * (v.float() - base['model'][k].float())
    meta = dict(base=a.base, parts=parts)
    tmp = a.out + '.tmp'
    torch.save(dict(model=out, cfg=base['cfg'], rope=base.get('rope'), mode='task_vector_merge', merge=meta), tmp)
    os.replace(tmp, a.out)
    print('MERGED', json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
