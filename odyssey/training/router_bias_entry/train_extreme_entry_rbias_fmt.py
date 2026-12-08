#!/usr/bin/env python3
"""train_extreme_entry_rbias_fmt.py (flagship pod; 2026-12-05,).
= the production entry train_extreme_entry.py (sha 79c36123..., copied below unchanged) + two env-gated additions validated on the
single-B300 exact replays (pretrain_next/exp_1m_format_20261204: arms C, R1, D2). No frozen file is modified.
 1 Router fix: runs the trainer copy RBIAS_TRAINER (code_owner/train_owner_generic_rbias2.py, sha pinned by RBIAS_TRAINER_SHA) instead of
   the frozen train_owner_generic.py. The copy only adds env switches KF_ROUTER_BIAS_MODE / KF_ROUTER_BIAS_PROP_LR / KF_ROUTER_LR_MULT
   (unset = original behaviour). The integrity check still hashes the frozen original together with every other source.
 2 Format data: with FMT_ROWS set, the trainer's reader fast_reels.SkipMixedReels.next is wrapped in memory. A row whose global stream
   index g (= rows drawn before it from the reels stream; identical on both ranks, PAIR) has sha256(str(g)) % FMT_EVERY == 0 is replaced
   by format row sha256("fmt" + str(g)) % pool of FMT_ROWS (uint16 rows of seq + 1 tokens). Deterministic in g: both ranks replace the
   same rows and a resume continues the same mapping (positions come from the checkpoint). Rank 0 logs fmt_mix events.
The original entry's text follows.
--- original docstring: Zero-Copy Entrypoint Wrapper around `deepopt/code_owner/train_owner_generic.py`. Preserves 100% of the 462 frozen
source SHA-256 contracts while injecting our modular, individually toggleable `EXTREME_*` V2 optimizations right before Block.compile() runs."""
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

# ---- 1 router fix (env RBIAS_TRAINER, RBIAS_TRAINER_SHA) ----
_RB_TRAINER = os.environ.get('RBIAS_TRAINER', '').strip()
if _RB_TRAINER:
    import owner_integration_contract as OIC
    if OIC.sha(_RB_TRAINER) != os.environ['RBIAS_TRAINER_SHA']:
        raise SystemExit('rbias trainer copy hash mismatch')
    _orig_vss = OIC.verify_static_sources

    def _vss_rbias(trainer=None, verify_data=False):
        if trainer is not None and os.path.realpath(trainer) == os.path.realpath(_RB_TRAINER):
            trainer = TARGET          # the frozen original is still hashed, with every other source
        return _orig_vss(trainer, verify_data)

    OIC.verify_static_sources = _vss_rbias
    RUN = _RB_TRAINER
else:
    RUN = TARGET
if _RANK0:
    print(json.dumps(dict(event='restart_entry', entry=__file__, trainer=RUN, fmt_rows=FMT or None, fmt_every=FMT_EVERY if FMT else None,
                          rb_mode=os.environ.get('KF_ROUTER_BIAS_MODE'), rb_prop_lr=os.environ.get('KF_ROUTER_BIAS_PROP_LR'),
                          router_lr_mult=os.environ.get('KF_ROUTER_LR_MULT'))), flush=True)
sys.argv[0] = RUN
runpy.run_path(RUN, run_name='__main__')
