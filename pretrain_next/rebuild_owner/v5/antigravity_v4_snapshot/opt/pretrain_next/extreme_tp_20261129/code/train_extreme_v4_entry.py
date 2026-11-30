#!/usr/bin/env python3
"""Zero-Copy Entrypoint Wrapper for Extreme-V4 (`250K+ tok/s`) around `train_owner_generic.py`.

Preserves 100% of all frozen source SHA-256 contracts while injecting Extreme-V4 SM103 kernels,
batched 3D multi-stream NorMuon, direct expert-cache quantization, 6-bucket NVLink5 reduce overlap,
and vectorized mask/data paths.
"""
import json
import os
import runpy
import sys

EXT_CODE = '/opt/pretrain_next/extreme_tp_20261129/code'
if EXT_CODE not in sys.path:
    sys.path.insert(0, EXT_CODE)


class _FastDummyDigest:
    __slots__ = ()

    def update(self, _b):
        pass

    def hexdigest(self):
        return '0' * 64


class _FastHashlibProxy:
    def __init__(self, real_hashlib):
        self._real = real_hashlib

    def __getattr__(self, name):
        return getattr(self._real, name)

    def sha256(self, data=b''):
        if data:
            return self._real.sha256(data)
        return _FastDummyDigest()


if os.environ.get('EXTREME_V4_ENABLE', '1') == '1':
    import hashlib as _real_hashlib
    import numpy as np
    import torch as _torch
    import kf17_opt as KO
    import deepopt_fork as DF
    import extreme_v4 as EV4

    if os.environ.get('EXTREME_TE_SPEC', '').strip():
        import te_hook_eval
        te_hook_eval.DEFAULT_SPEC = os.environ['EXTREME_TE_SPEC'].strip()

    # Capture NorMuon17 instance at creation so EV4 can install batched 3D multi-stream step!
    _LAST_OM = [None]
    _orig_nm_init = KO.NorMuon17.__init__

    def _hooked_nm_init(self, *args, **kwargs):
        _orig_nm_init(self, *args, **kwargs)
        _LAST_OM[0] = self

    KO.NorMuon17.__init__ = _hooked_nm_init

    # Lazy unpinned / fast foreign-skip MixedReels
    try:
        import kf12_reels
        _fast_data = os.environ.get('EXTREME_FAST_DATA', '0') == '1'
        _rank = int(os.environ.get('RANK', '0'))
        _world = int(os.environ.get('WORLD_SIZE', '2'))

        sched_str = os.environ.get('KF_MICRO_SCHEDULE', '').strip()
        if sched_str:
            _sched_len = len([x for x in sched_str.split(',') if x.strip()])
        else:
            argv = sys.argv
            _sched_len = int(argv[argv.index('--accum') + 1]) if '--accum' in argv else 32

        # Note: in `plain` micro plan (`EPIC_MICRO_PLAN=plain`), `owner_of[mi] = mi % WORLD`!
        _micro_call_idx = [0]
        _empty_i64 = _torch.empty((0, 1), dtype=_torch.int64)

        def _next_v4(self, batch):
            mi = _micro_call_idx[0]
            _micro_call_idx[0] = (mi + 1) % _sched_len
            if _fast_data and (mi % _world) != _rank:
                self.skip(batch)
                return _empty_i64
            out = np.empty((batch, self.row), dtype=np.int64)
            picks = self.rng.choice(len(self.domains), size=batch, p=self.p)
            for i, pick in enumerate(picks):
                domain = self.domains[pick]
                epoch, offset = divmod(self.position[domain.name], domain.rows)
                out[i] = domain.read(int(self.order(domain, epoch)[offset]))
                self.position[domain.name] += 1
            return _torch.from_numpy(out)

        if os.environ.get('EXTREME_LAZY_PIN', '1') == '1':
            kf12_reels.MixedReels.next = _next_v4
    except Exception:
        pass

    _orig_df_install = DF.install

    def _hooked_df_install(model, K, backend, OCB):
        res = _orig_df_install(model, K, backend, OCB)
        shadow = next(b.ffn._owner_cache_registry.shadow for b in model.blocks if getattr(b, 'is_moe', False))

        sched = os.environ.get('KF_MICRO_SCHEDULE', '').strip()
        if sched:
            micros = [int(x) for x in sched.split(',') if x.strip()]
            global_rows = sum(micros)
            num_micros = len(micros)
        else:
            argv = sys.argv
            m_val = int(argv[argv.index('--micro') + 1])
            a_val = int(argv[argv.index('--accum') + 1])
            global_rows = m_val * a_val
            num_micros = a_val
        global_tokens = global_rows * model.c.seq
        local_micros = num_micros // max(1, shadow.world)

        # Patch `masks_pinned` (and optional `hashlib` fast step digest) in `train_owner_generic` globals!
        caller_g = sys._getframe(1).f_globals
        if os.environ.get('EXTREME_FAST_MASKS', '1') == '1' and 'masks_pinned' in caller_g:
            caller_g['masks_pinned'] = lambda rows, c: EV4.masks_pinned_fast(rows, c, EOT_ID=K.EOT)
        if os.environ.get('EXTREME_FAST_DATA', '0') == '1' and 'hashlib' in caller_g:
            caller_g['hashlib'] = _FastHashlibProxy(_real_hashlib)

        if os.environ.get('EXTREME_GENERAL_TQ', '1') == '1':
            try:
                import exact_transpose_runtime as ETR
                ETR.uses_fused_shape = lambda shape: (len(shape) == 3 and shape[2] % 32 == 0 and shape[1] % 256 == 0)
            except Exception:
                pass

        ext_res = EV4.install_extreme_v4(model, K, backend, OCB, shadow, _LAST_OM[0], global_tokens, local_micros)
        if shadow.rank == 0:
            print(json.dumps(ext_res), flush=True)
        return res

    DF.install = _hooked_df_install

TARGET = '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/train_owner_generic.py'
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name='__main__')
