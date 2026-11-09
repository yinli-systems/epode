#!/usr/bin/env python3
"""Uniform weight average ("model soup") of E06 checkpoints from the same mid-training run.

The checkpoints share one initialization and one DiLoCo trajectory (all saved right after an outer sync), so a plain
average of their parameters is the soup OLMo 3 and Instella-MoE use. Every floating tensor is averaged in fp32 and cast
back to its stored dtype; non-floating tensors must be identical. The output keeps E06's checkpoint keys (model, cfg,
rope, step, mode), so load_model and eval_e06.py read it directly.
usage: soup_e06.py OUT.pt CKPT1.pt CKPT2.pt [...]
"""
import hashlib, sys
import torch


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    assert len(paths) >= 2, 'need at least two checkpoints'
    first = torch.load(paths[0], map_location='cpu', weights_only=False, mmap=True)
    keys = list(first['model'].keys())
    acc = {k: first['model'][k].float().clone() if first['model'][k].is_floating_point() else first['model'][k].clone() for k in keys}
    steps = [first.get('step')]
    for p in paths[1:]:
        sd = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
        assert list(sd['model'].keys()) == keys, f'{p}: parameter names differ'
        assert sd.get('rope') == first.get('rope'), f'{p}: rope metadata differs'
        for k in keys:
            v = sd['model'][k]
            if v.is_floating_point():
                acc[k] += v.float()
            else:
                assert torch.equal(v, acc[k]), f'{p}: non-float tensor {k} differs'
        steps.append(sd.get('step')); del sd
    n = len(paths)
    model = {k: (acc[k] / n).to(first['model'][k].dtype) if first['model'][k].is_floating_point() else acc[k] for k in keys}
    sig = hashlib.sha256(b''.join(model[k].float().flatten()[::4099].numpy().tobytes() for k in keys[:: max(1, len(keys) // 32)])).hexdigest()[:16]
    torch.save(dict(model=model, cfg=first.get('cfg'), rope=first.get('rope'), step=f"soup{'+'.join(map(str, steps))}",
                    mode='soup', soup_of=paths), out + '.tmp')
    import os
    os.replace(out + '.tmp', out)
    print('SOUP', out, 'of steps', steps, 'tensors', len(keys), 'sig', sig, flush=True)


if __name__ == '__main__':
    main()
