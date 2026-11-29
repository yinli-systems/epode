#!/usr/bin/env python3
"""Zero-Copy Entrypoint Wrapper around `deepopt/code_owner/train_owner_generic.py`.

Preserves 100% of the 462 frozen source SHA-256 contracts while injecting our modular,
individually toggleable `EXTREME_*` optimizations right before `Block.compile()` runs!
"""
import functools
import json
import os
import runpy
import sys

EXT_CODE = '/opt/pretrain_next/extreme_tp_20261129/code'
if EXT_CODE not in sys.path:
    sys.path.insert(0, EXT_CODE)

if os.environ.get('EXTREME_ENABLE', '0') == '1':
    import deepopt_fork as DF
    import deepopt_qk as DQK
    import extreme_install as EI
    import extreme_ops as EO

    _orig_df_install = DF.install

    def _hooked_df_install(model, K, backend, OCB):
        res = _orig_df_install(model, K, backend, OCB)
        import split_ce
        ce_fn = functools.partial(
            split_ce.softcap_loss_grad_inplace,
            tile=int(os.environ.get('KF_CE_TILE', '4096')),
            num_warps=int(os.environ.get('KF_CE_WARPS', '4')),
        )
        # Compute exact global tokens per step from CLI (--micro, --accum, or KF_MICRO_SCHEDULE)
        sched = os.environ.get('KF_MICRO_SCHEDULE', '')
        if sched:
            global_rows = sum(int(x) for x in sched.split(',') if x.strip())
        else:
            # Parse --micro and --accum from sys.argv
            argv = sys.argv
            m_val = int(argv[argv.index('--micro') + 1])
            a_val = int(argv[argv.index('--accum') + 1])
            global_rows = m_val * a_val
        global_tokens = global_rows * model.c.seq

        ext_res = EI.install_all(model, K, backend, OCB, DQK, ce_fn, global_tokens)
        print(json.dumps(ext_res), flush=True)

        # Also generalize ExactTranspose (`DEEPOPT_FUSED_TQ=1`) to any shape with I%32==0, O%256==0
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
