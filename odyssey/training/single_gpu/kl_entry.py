#!/usr/bin/env python3
"""kl_entry.py: entry point of Odyssey 15B's single-GPU continuation. It wraps the trainer with two hooks:
1. format data: when FMT_ROWS is set, a training row whose global index g satisfies sha256(str(g)) % FMT_EVERY == 0 is replaced by
   format row sha256("fmt" + g) % pool, so the replacement is deterministic in the global row index;
2. router-bias entry: preloads the checkpoint before optimiser offload and runs the trainer copy named by RBIAS_TRAINER."""
import json, os, runpy, sys
# ---- 2 format data (env FMT_ROWS, FMT_EVERY) ----
import hashlib
import importlib.abc
import importlib.machinery

FMT = os.environ.get('FMT_ROWS', '').strip()
FMT_EVERY = int(os.environ.get('FMT_EVERY', '250'))
_RANK0 = os.environ.get('RANK', '0') == '0'


def _install_fmt(mod):
    import numpy as np
    import torch as _t
    width = int(os.environ.get('FMT_ROW_TOKENS', '4097'))
    flat = np.memmap(FMT, dtype=np.uint16, mode='r')
    if flat.size % width:
        raise SystemExit(f'FMT_ROWS {FMT}: {flat.size} tokens is not a multiple of {width}')
    rows = flat.reshape(-1, width)
    n = len(rows)
    cls = mod.SkipMixedReels
    st = dict(seen=0, rep=0)

    def nxt(self, batch):
        base = sum(self.position.values())
        out = super(cls, self).next(batch)          # the base class's next as it is now (the entry's unpinned version)
        if out.shape[1] != width:
            raise SystemExit(f'format rows have {width} tokens, training rows {out.shape[1]}')
        for j in range(batch):
            g = base + j
            if int(hashlib.sha256(str(g).encode()).hexdigest()[:8], 16) % FMT_EVERY == 0:
                k = int(hashlib.sha256(('fmt' + str(g)).encode()).hexdigest()[:12], 16) % n
                out[j] = _t.from_numpy(rows[k].astype(np.int64))
                st['rep'] += 1
        before = st['seen']
        st['seen'] += batch
        if _RANK0 and (before == 0 or before // 1048576 != st['seen'] // 1048576):
            print(json.dumps(dict(event='fmt_mix', rows_seen=st['seen'], fmt_rows=st['rep'], share=round(st['rep'] / st['seen'], 5),
                                  pool=n, stream_pos=base + batch)), flush=True)
        return out

    cls.next = nxt
    if _RANK0:
        print(json.dumps(dict(event='fmt_mix_installed', rows=FMT, every=FMT_EVERY, pool=n, fast_reels=mod.__file__)), flush=True)


class _FmtHook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != 'fast_reels':
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)   # the trainer's own sys.path at import time
        if spec is None or spec.loader is None:
            return spec
        ex = spec.loader.exec_module

        def exec_module(module):
            ex(module)
            _install_fmt(module)
        spec.loader.exec_module = exec_module
        return spec


if FMT:
    sys.meta_path.insert(0, _FmtHook())


sys.argv[0] = '/opt/extreme_1gpu_20261203/code/train_1gpu_rbias_entry.py'
runpy.run_path('/opt/extreme_1gpu_20261203/code/train_1gpu_rbias_entry.py', run_name='__main__')
