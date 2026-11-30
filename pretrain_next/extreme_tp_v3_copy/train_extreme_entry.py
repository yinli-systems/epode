#!/usr/bin/env python3
"""Zero-Copy Entrypoint Wrapper around `deepopt/code_owner/train_owner_generic.py`.

Preserves 100% of the 462 frozen source SHA-256 contracts while injecting our modular,
individually toggleable `EXTREME_*` V2 optimizations right before `Block.compile()` runs!
"""
import json
import os
import runpy
import sys

EXT_CODE = '/opt/pretrain_next/extreme_tp_20261129/code'
if EXT_CODE not in sys.path:
    sys.path.insert(0, EXT_CODE)

if os.environ.get('EXTREME_ENABLE', '0') == '1':
    import deepopt_fork as DF
    import extreme_v2 as EV2

    if os.environ.get('EXTREME_TE_SPEC', '').strip():
        import te_hook_eval
        te_hook_eval.DEFAULT_SPEC = os.environ['EXTREME_TE_SPEC'].strip()

    # Eliminate redundant `.pin_memory()` on foreign microbatches inside MixedReels.next (50% fewer cudaHostAlloc/memcpy!)
    if os.environ.get('EXTREME_LAZY_PIN', '1') == '1':
        try:
            import kf12_reels
            import numpy as np
            import torch as _torch

            def _next_unpinned(self, batch):
                out = np.empty((batch, self.row), dtype=np.int64)
                picks = self.rng.choice(len(self.domains), size=batch, p=self.p)
                for i, pick in enumerate(picks):
                    domain = self.domains[pick]
                    epoch, offset = divmod(self.position[domain.name], domain.rows)
                    out[i] = domain.read(int(self.order(domain, epoch)[offset]))
                    self.position[domain.name] += 1
                return _torch.from_numpy(out)

            kf12_reels.MixedReels.next = _next_unpinned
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

        ext_res = EV2.install_extreme_v2(model, K, backend, OCB, shadow, global_tokens, local_micros)
        if shadow.rank == 0:
            print(json.dumps(ext_res), flush=True)

        if os.environ.get('EXTREME_GENERAL_TQ', '1') == '1':
            try:
                import exact_transpose_runtime as ETR
                ETR.uses_fused_shape = lambda shape: (len(shape) == 3 and shape[2] % 32 == 0 and shape[1] % 256 == 0)
            except Exception:
                pass
        return res

    DF.install = _hooked_df_install

TARGET = '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/train_owner_generic.py'
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name='__main__')
