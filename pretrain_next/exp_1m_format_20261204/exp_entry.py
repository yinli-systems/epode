#!/usr/bin/env python3
"""exp_entry.py <train_1gpu_rbias_entry.py args> (experiment pod; 2026-12-04, arm C = format data). Wraps the single-GPU entry: when
EXP_FMT_ROWS is set, kf12_reels.MixedReels.next (inherited by fast_reels.SkipMixedReels, the trainer's reader) is wrapped IN MEMORY so that
every training row whose global index g (= rows drawn before it, counted from the reels position) satisfies sha256(g) % EXP_FMT_EVERY == 0
is replaced by the next format-data row (rows.u16 from build_format_data*.py). The other rows are untouched, so arm C reads exactly arm A's
rows except the replaced ~1/EXP_FMT_EVERY. No file of the frozen stack is modified. Prints a fmt_mix event every 102,400 rows.
v3 (12-04 23:10 Dubai): v2 wrapped kf12_reels.MixedReels.next right after import, but the single-GPU entry (EXTREME_LAZY_PIN) then assigns
its own MixedReels.next = _next_unpinned, so the wrapper was dropped (arm C loss == arm A to all digits at 7001/7002). Now the wrapper is set on
the trainer's reader subclass fast_reels.SkipMixedReels and calls the base class's CURRENT next at call time (super()), so the entry's
replacement is used underneath and nothing can override the wrapper.
v2 (12-04 22:50 Dubai): v1 put /opt/keyframe-v12-20261106 first on sys.path and imported kf12_reels itself, so the trainer later got
kf12_model from there and the owner integration contract stopped it (module_origin_mismatch:kf12_model). Now NOTHING is imported or added
to sys.path up front: a meta-path hook lets the trainer import its modules through its own sys.path, then wraps MixedReels.next right after
the module has executed (and logs the file it came from)."""
import hashlib, importlib.abc, importlib.machinery, json, os, runpy, sys
FMT = os.environ.get("EXP_FMT_ROWS"); EVERY = int(os.environ.get("EXP_FMT_EVERY", "20"))


def _install(mod):
    import numpy as np, torch
    rows = np.memmap(FMT, dtype=np.uint16, mode="r").reshape(-1, 4097)
    st = dict(ptr=0, seen=0)
    cls = mod.SkipMixedReels

    def nxt(self, batch):
        base = sum(self.position.values())
        out = super(cls, self).next(batch)                               # the base class's next as it is NOW (the entry's version)
        for j in range(batch):
            if int(hashlib.sha256(str(base + j).encode()).hexdigest()[:8], 16) % EVERY == 0:
                out[j] = torch.from_numpy(rows[st["ptr"] % len(rows)].astype(np.int64)); st["ptr"] += 1
        before = st["seen"]; st["seen"] += batch
        if before // 102400 != st["seen"] // 102400 or before == 0:
            print(json.dumps(dict(event="fmt_mix", rows_seen=st["seen"], fmt_rows=st["ptr"], share=round(st["ptr"] / st["seen"], 4),
                                  fmt_pool=len(rows))), flush=True)
        return out
    cls.next = nxt
    print(json.dumps(dict(event="fmt_mix_installed", rows=FMT, every=EVERY, pool=len(rows), fast_reels=mod.__file__)), flush=True)


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "fast_reels": return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)      # the trainer's own sys.path at import time
        if spec is None or spec.loader is None: return spec
        ex = spec.loader.exec_module

        def exec_module(module):
            ex(module); _install(module)
        spec.loader.exec_module = exec_module
        return spec


if FMT:
    sys.meta_path.insert(0, _Hook())
runpy.run_path("/opt/extreme_1gpu_20261203/code/train_1gpu_rbias_entry.py", run_name="__main__")
